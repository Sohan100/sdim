#pragma once

#include <Python.h>
#include <nanobind/nanobind.h>

#include <optional>
#include <string_view>

namespace sdim_native {

// The UTF-8 bytes of a str, which the str keeps, or nothing if it has a lone surrogate, as a str from
// open(..., errors="surrogateescape") can. A text argument of a function for Python is a handle that goes through here, since nanobind
// refuses such a str with a TypeError about the signature. The caller leaves the text to the code in Python, which reads it or words the error.
inline std::optional<std::string_view> utf8_of(PyObject* text) {
    Py_ssize_t size = 0;
    const char* const data = PyUnicode_AsUTF8AndSize(text, &size);
    if (data != nullptr) return std::string_view(data, static_cast<std::size_t>(size));
    if (!PyErr_ExceptionMatches(PyExc_UnicodeEncodeError)) throw nanobind::python_error();
    PyErr_Clear();
    return std::nullopt;
}

}  // namespace sdim_native
