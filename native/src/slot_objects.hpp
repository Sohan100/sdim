// Python objects made in C++ field by field, where Python may have no memory for one: every request is checked. Private.
#pragma once

#include <nanobind/nanobind.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <structmember.h>

namespace sdim_native {

inline void check(bool ok) {
    if (!ok) throw nanobind::python_error();
}

inline nanobind::object made(PyObject* object) {
    check(object != nullptr);
    return nanobind::steal(object);
}

inline nanobind::object number(std::int64_t value) { return made(PyLong_FromLongLong(value)); }

// A tuple of numbers or empty tuples, which can be in no cycle. The garbage collector lets go of such a tuple when it first
// sees it, and a dict of them then never gets to it.
inline nanobind::object plain(nanobind::object tuple) {
    if (PyObject_GC_IsTracked(tuple.ptr())) PyObject_GC_UnTrack(tuple.ptr());
    return tuple;
}

inline nanobind::object tuple_of(std::initializer_list<PyObject*> items) {
    const nanobind::object out = made(PyTuple_New(static_cast<Py_ssize_t>(items.size())));
    Py_ssize_t at = 0;
    for (PyObject* item : items) PyTuple_SET_ITEM(out.ptr(), at++, Py_NewRef(item));
    return out;
}

inline nanobind::object numbers(std::uint32_t a, std::uint32_t b) {
    const nanobind::object first = number(a), second = number(b);
    return plain(tuple_of({first.ptr(), second.ptr()}));
}

// A class with __slots__ whose objects are made without __init__, which only stores what it gets. Each slot is written once.
template <std::size_t N>
class SlotClass {
public:
    SlotClass(nanobind::handle type, const std::array<const char*, N>& names) : type_(reinterpret_cast<PyTypeObject*>(type.ptr())) {
        for (std::size_t i = 0; i < N; ++i) {
            const nanobind::object slot = nanobind::steal(PyObject_GetAttrString(type.ptr(), names[i]));
            check(slot.is_valid());
            if (!PyObject_TypeCheck(slot.ptr(), &PyMemberDescr_Type)) throw nanobind::type_error("a field without a slot");
            offsets_[i] = reinterpret_cast<PyMemberDescrObject*>(slot.ptr())->d_member->offset;
        }
    }

    nanobind::object make(PyObject* no_arguments, const std::array<PyObject*, N>& values) const {
        PyObject* made = type_->tp_new(type_, no_arguments, nullptr);
        check(made != nullptr);
        for (std::size_t i = 0; i < N; ++i)
            *reinterpret_cast<PyObject**>(reinterpret_cast<char*>(made) + offsets_[i]) = Py_NewRef(values[i]);
        return nanobind::steal(made);
    }

private:
    PyTypeObject* type_;
    std::array<Py_ssize_t, N> offsets_{};
};

}  // namespace sdim_native
