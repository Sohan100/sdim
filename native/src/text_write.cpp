// Native writers for the text form of a detector error model.
//
// sdim.dem.DetectorErrorModel.__str__ calls these, and keeps its Python loop for everything else. They give the same
// text as that loop, and return None for any input they are not certain of (another type, a value out of range), so
// the Python loop then runs and raises or writes what it always did. They hold the GIL, since they read Python
// objects.
#include <nanobind/nanobind.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <string>
#include <string_view>
#include <vector>

#include "model_store.hpp"
#include "text_write.hpp"
#include "signals.hpp"

namespace nb = nanobind;

namespace sdim_native {
namespace {

// repr(value) of a Python float.
bool append_repr(std::string& out, double value) {
    char* text = PyOS_double_to_string(value, 'r', 0, Py_DTSF_ADD_DOT_0, nullptr);
    if (!text) {
        PyErr_Clear();
        return false;
    }
    out += text;
    PyMem_Free(text);
    return true;
}

void append_int(std::string& out, long long value) {
    char buffer[24];
    char* end = buffer + sizeof(buffer);
    char* p = end;
    unsigned long long v = value < 0 ? 0ULL - static_cast<unsigned long long>(value)
                                     : static_cast<unsigned long long>(value);
    do {
        *--p = static_cast<char>('0' + v % 10);
        v /= 10;
    } while (v);
    if (value < 0) *--p = '-';
    out.append(p, static_cast<std::size_t>(end - p));
}

// An exact Python int that fits int64.
bool exact_int(PyObject* object, long long& value) {
    if (!object || !PyLong_CheckExact(object)) return false;
    int overflow = 0;
    value = PyLong_AsLongLongAndOverflow(object, &overflow);
    return !overflow;
}

// An exact Python str as UTF-8 (False for surrogates, which UTF-8 cannot hold).
bool exact_str(PyObject* object, const char*& data, Py_ssize_t& size) {
    if (!object || !PyUnicode_CheckExact(object)) return false;
    data = PyUnicode_AsUTF8AndSize(object, &size);
    if (!data) {
        PyErr_Clear();
        return false;
    }
    return true;
}

// Whether str.splitlines would split this UTF-8 text.
bool has_line_break(const char* data, Py_ssize_t size) {
    const auto* s = reinterpret_cast<const unsigned char*>(data);
    for (Py_ssize_t i = 0; i < size; ++i) {
        const unsigned char c = s[i];
        if (c == '\n' || c == '\r' || c == 0x0B || c == 0x0C || c == 0x1C || c == 0x1D || c == 0x1E)
            return true;
        if (c == 0xC2 && i + 1 < size && s[i + 1] == 0x85) return true;
        if (c == 0xE2 && i + 2 < size && s[i + 1] == 0x80 && (s[i + 2] == 0xA8 || s[i + 2] == 0xA9))
            return true;
    }
    return false;
}

nb::object to_str(const std::string& text) {
    PyObject* out = PyUnicode_DecodeUTF8(text.data(), static_cast<Py_ssize_t>(text.size()), nullptr);
    if (!out) throw nb::python_error();
    return nb::steal(out);
}

// A field name as an interned str. Raises where there is no memory for it.
nb::object interned(const char* name) {
    PyObject* made = PyUnicode_InternFromString(name);
    if (!made) throw nb::python_error();
    return nb::steal(made);
}

struct Names {
    nb::object probability = interned("probability"), generators = interned("generators"), source = interned("source"), table = interned("table");
};

// The ERROR lines of DetectorErrorModel.__str__, each ending in "\n".
nb::object dem_text(nb::handle mechanisms, int64_t num_detectors, nb::handle table_names, nb::handle cls) {
    PyObject* list = mechanisms.ptr();
    if (!PyList_CheckExact(list) || !PyDict_CheckExact(table_names.ptr()) || num_detectors < 0) return nb::none();
    const Names names;
    std::string out;
    std::vector<std::pair<long long, long long>> items;
    const Py_ssize_t count = PyList_GET_SIZE(list);
    out.reserve(static_cast<std::size_t>(count) * 64);
    for (Py_ssize_t index = 0; index < PyList_GET_SIZE(list); ++index) {
        nb::object mechanism = nb::borrow(PyList_GET_ITEM(list, index));
        if (reinterpret_cast<PyObject*>(Py_TYPE(mechanism.ptr())) != cls.ptr()) return nb::none();
        nb::object generators = nb::steal(PyObject_GetAttr(mechanism.ptr(), names.generators.ptr()));
        nb::object source = nb::steal(PyObject_GetAttr(mechanism.ptr(), names.source.ptr()));
        nb::object table = nb::steal(PyObject_GetAttr(mechanism.ptr(), names.table.ptr()));
        if (!generators.is_valid() || !source.is_valid() || !table.is_valid()) {
            if (!sdim_native::drop_expected_error()) throw nb::python_error();
            return nb::none();
        }
        if (!PyList_CheckExact(generators.ptr())) return nb::none();
        const bool has_table = !table.is_none();
        if (has_table) {
            nb::object key = nb::steal(PyLong_FromVoidPtr(table.ptr()));
            if (!key.is_valid()) throw nb::python_error();
            PyObject* name = PyDict_GetItemWithError(table_names.ptr(), key.ptr());
            const char* data;
            Py_ssize_t size;
            if (!name) {
                PyErr_Clear();
                return nb::none();
            }
            if (!exact_str(name, data, size)) return nb::none();
            out += "ERROR[";
            out.append(data, static_cast<std::size_t>(size));
            out += "] ";
        } else {
            nb::object probability = nb::steal(PyObject_GetAttr(mechanism.ptr(), names.probability.ptr()));
            if (!probability.is_valid()) {
                if (!sdim_native::drop_expected_error()) throw nb::python_error();
                return nb::none();
            }
            if (!PyFloat_CheckExact(probability.ptr())) return nb::none();
            out += "ERROR(";
            if (!append_repr(out, PyFloat_AS_DOUBLE(probability.ptr()))) return nb::none();
            out += ") ";
        }
        for (Py_ssize_t g = 0; g < PyList_GET_SIZE(generators.ptr()); ++g) {
            if (g) out += " | ";
            PyObject* generator = PyList_GET_ITEM(generators.ptr(), g);
            if (!PyDict_CheckExact(generator)) return nb::none();
            items.clear();
            PyObject *key, *value;
            Py_ssize_t position = 0;
            while (PyDict_Next(generator, &position, &key, &value)) {
                long long t, v;
                if (!exact_int(key, t) || !exact_int(value, v)) return nb::none();
                items.emplace_back(t, v);
            }
            std::sort(items.begin(), items.end());
            bool first = true;
            for (const auto& [t, v] : items) {
                if (!first) out += ' ';
                first = false;
                if (t < num_detectors) {
                    out += 'D';
                    append_int(out, t);
                } else {
                    out += 'L';
                    append_int(out, t - num_detectors);
                }
                out += '=';
                append_int(out, v);
            }
            if (items.empty() && has_table) out += '0';
        }
        const int truth = PyObject_IsTrue(source.ptr());
        if (truth < 0) {
            if (!sdim_native::drop_expected_error()) throw nb::python_error();
            return nb::none();
        }
        if (truth) {
            const char* data;
            Py_ssize_t size;
            if (!exact_str(source.ptr(), data, size) || has_line_break(data, size)) return nb::none();
            out += " # ";
            out.append(data, static_cast<std::size_t>(size));
        }
        out += '\n';
    }
    return to_str(out);
}

// dem_text of the arrays of a sdim._model_store.ModelStore, whose sources hold no line break.
nb::object dem_text_columns(ConstDoubleVector probability, ConstInt64Vector first_in, ConstInt64Vector offset_in,
                            ConstInt64Vector target_in, ConstInt64Vector value_in, int64_t num_detectors,
                            ConstInt64Vector source_first, nb::handle source_rows, nb::handle names,
                            std::optional<ConstInt64Vector> pick_first, std::optional<ConstInt64Vector> pick) {
    if (num_detectors < 0) return nb::none();      // as dem_text
    const std::size_t m = probability.shape(0);
    const I64Span first{first_in.data(), first_in.shape(0)}, offset{offset_in.data(), offset_in.shape(0)};
    const int64_t *target = target_in.data(), *value = value_in.data();
    if (offset.n == 0 || value_in.shape(0) != target_in.shape(0) || !splits(first, m, offset.n - 1) ||
        !splits(offset, offset.n - 1, target_in.shape(0)))
        throw nb::value_error("the columns of the model do not fit together");
    const SourceTexts sources(m, source_first, source_rows, names, pick_first, pick);
    std::string out;
    out.reserve(m * 64);
    // The texts of the last few distinct probabilities: a model repeats a handful over its lines.
    std::vector<std::pair<uint64_t, std::string>> written;
    std::size_t next = 0;
    std::vector<std::pair<int64_t, int64_t>> items;
    auto put = [&](int64_t t, int64_t v) {
        char text[48];
        char* at = text;
        *at++ = t < num_detectors ? 'D' : 'L';
        write_int(at, t < num_detectors ? t : t - num_detectors);
        *at++ = '=';
        write_int(at, v);
        out.append(text, static_cast<std::size_t>(at - text));
    };
    for (std::size_t i = 0; i < m; ++i) {
        uint64_t bits;
        std::memcpy(&bits, probability.data() + i, sizeof bits);
        std::size_t k = 0;
        while (k < written.size() && written[k].first != bits) ++k;
        if (k == written.size()) {
            std::string text = "ERROR(";
            if (!append_repr(text, probability.data()[i])) return nb::none();
            text += ") ";
            if (written.size() < 16) {
                written.emplace_back(bits, std::move(text));
            } else {
                k = next;
                next = (next + 1) % written.size();
                written[k] = {bits, std::move(text)};
            }
        }
        out += written[k].second;
        for (int64_t g = first.p[i]; g < first.p[i + 1]; ++g) {
            if (g != first.p[i]) out += " | ";
            const int64_t lo = offset.p[g], hi = offset.p[g + 1];
            if (std::is_sorted(target + lo, target + hi)) {
                for (int64_t e = lo; e < hi; ++e) {
                    if (e != lo) out += ' ';
                    put(target[e], value[e]);
                }
                continue;
            }
            items.clear();
            for (int64_t e = lo; e < hi; ++e) items.emplace_back(target[e], value[e]);
            std::sort(items.begin(), items.end());
            for (std::size_t e = 0; e < items.size(); ++e) {
                if (e != 0) out += ' ';
                put(items[e].first, items[e].second);
            }
        }
        // An empty source has no comment.
        const std::size_t before = out.size();
        out += " # ";
        sources.append(out, i);
        if (out.size() == before + 3) out.resize(before);
        out += '\n';
    }
    return to_str(out);
}

}  // namespace

void bind_text_write(nb::module_& m) {
    m.def("dem_text", &dem_text);
    m.def("dem_text_columns", &dem_text_columns, nb::arg("probability").noconvert(), nb::arg("first").noconvert(),
          nb::arg("offset").noconvert(), nb::arg("target").noconvert(), nb::arg("coefficient").noconvert(),
          nb::arg("num_detectors"), nb::arg("source_first").noconvert(), nb::arg("source_rows"),
          nb::arg("names").none(), nb::arg("pick_first").noconvert().none(), nb::arg("pick").noconvert().none());
}

}  // namespace sdim_native
