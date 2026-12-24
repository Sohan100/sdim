// What the base classes of PauliString and CliffordString share: where a string is.
//
// A string has one home.  Either an object here holds it (Held::core), or its Python object does, as one immutable
// value under "_value" in its __dict__.  Nothing else of a string is in __dict__.
//
// Python may run in between two calls of CPython that make an object, another thread or a finaliser, and change the
// string.  So
// - moving a string from its __dict__ to here, and every write, calls nothing that may run Python code,
// - a write drops the value that was made of the held string and counts up `version`,
// - a value made in Python is put in place only if the value it was made from is still the string's,
// - a read hands out a value made of copies, which is kept only if `version` is still the one it began with,
// - memory is shared between snapshots and copied before a write while a snapshot has it.
#pragma once

#include <nanobind/nanobind.h>

#include <cstdint>
#include <memory>
#include <vector>

namespace sdim_native {
namespace nb = nanobind;

struct Dict {
    PyObject* object;
    explicit Dict(nb::handle self) : object(PyObject_GenericGetDict(self.ptr(), nullptr)) {
        if (!object) throw nb::python_error();
    }
    ~Dict() { Py_DECREF(object); }
    Dict(const Dict&) = delete;
    Dict& operator=(const Dict&) = delete;
};

inline PyObject* value_key() {
    static PyObject* key = PyUnicode_InternFromString("_value");
    return key;
}

// The value in the __dict__ of dict, or an empty object.
inline nb::object python_value(const Dict& dict) { return nb::borrow(PyDict_GetItem(dict.object, value_key())); }

template <class Core>
struct Held {
    Core core;                      // the core has no memory while the string is not here
    std::uint64_t version = 0;      // the number of writes
    nb::object value;               // the value made of core, until the next write
};

// The memory of d for writing: a copy if a snapshot has it too.
inline void writable(std::shared_ptr<std::vector<std::uint64_t>>& d) {
    if (d.use_count() > 1) d = std::make_shared<std::vector<std::uint64_t>>(*d);
}

// After a write.  Gives the value made of the string before it, which the caller lets go of when it is done, as that
// can run Python code (a weak reference's callback).
template <class Core>
[[nodiscard]] nb::object written(Held<Core>& held) {
    ++held.version;
    nb::object old = std::move(held.value);
    held.value = nb::object();
    return old;
}

// value becomes the string, which Python's object then holds.
template <class Core>
void put(nb::handle self, nb::handle value) {
    const Dict dict(self);
    Held<Core>& held = *nb::inst_ptr<Held<Core>>(self);
    const nb::object before = python_value(dict);       // let go of at the end
    if (PyDict_SetItem(dict.object, value_key(), value.ptr()) != 0) throw nb::python_error();
    held.core = Core{};
    const nb::object made = written(held);
}

// put, if old is still the value of the string, else false.  No Python code runs between the two.
template <class Core>
bool replace(nb::handle self, nb::handle old, nb::handle value) {
    Held<Core>& held = *nb::inst_ptr<Held<Core>>(self);
    if (held.core.holds()) {
        if (held.value.ptr() != old.ptr()) return false;
    } else {
        const Dict dict(self);
        if (python_value(dict).ptr() != old.ptr()) return false;
    }
    put<Core>(self, value);
    return true;
}

// The value of the string as it is now.  make(self, core) makes one of a held string.
template <class Core, class Make>
nb::object read(nb::handle self, Make make) {
    Held<Core>& held = *nb::inst_ptr<Held<Core>>(self);
    if (!held.core.holds()) {
        const Dict dict(self);
        nb::object found = python_value(dict);
        if (!found.is_valid()) throw nb::attribute_error("this string was not made.");
        return found;
    }
    if (held.value.is_valid()) return held.value;
    const std::uint64_t version = held.version;
    const Core core = held.core;
    nb::object made = make(self, core);
    if (held.core.holds() && held.version == version) {
        if (!held.value.is_valid()) held.value = made;
        return held.value;
    }
    return made;
}

// A new string of type with nothing in it.
template <class Core>
nb::object blank(nb::handle type) {
    nb::object made = nb::inst_alloc(type);
    new (nb::inst_ptr<Held<Core>>(made)) Held<Core>{};
    nb::inst_mark_ready(made);
    return made;
}

// tp_new that takes and ignores the arguments of the Python class, which are those of its __init__.
template <class Core>
PyObject* core_new(PyTypeObject* type, PyObject*, PyObject*) {
    try {
        return blank<Core>(reinterpret_cast<PyObject*>(type)).release().ptr();
    } catch (const std::exception& error) {
        PyErr_SetString(PyExc_MemoryError, error.what());
        return nullptr;
    }
}

}  // namespace sdim_native
