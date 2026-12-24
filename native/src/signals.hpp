// Dropping a Python error for a fallback without losing what a signal handler raised.
#pragma once

#include <nanobind/nanobind.h>

namespace sdim_native {

// For a failed call into Python that the caller answers by doing the work another way. Clears the
// error and returns true, unless it is not an Exception (KeyboardInterrupt, SystemExit, ...) or a
// signal handler raised it (see sdim._signals): then it stays set and the result is false.
inline bool drop_expected_error() {
    PyObject *type = nullptr, *value = nullptr, *traceback = nullptr;
    PyErr_Fetch(&type, &value, &traceback);
    if (type == nullptr) return true;
    bool keep = !PyErr_GivenExceptionMatches(type, PyExc_Exception);
    // Without a traceback no Python frame, and so no handler, was on the way.
    if (!keep && traceback != nullptr) {
        PyErr_NormalizeException(&type, &value, &traceback);
        PyException_SetTraceback(value, traceback);
        PyObject* module = PyImport_ImportModule("sdim._signals");
        PyObject* found = module ? PyObject_CallMethod(module, "raised_by_signal_handler", "O", value) : nullptr;
        keep = found == Py_True;
        Py_XDECREF(found);
        Py_XDECREF(module);
        PyErr_Clear();
    }
    if (keep) {
        PyErr_Restore(type, value, traceback);
        return false;
    }
    Py_XDECREF(type);
    Py_XDECREF(value);
    Py_XDECREF(traceback);
    return true;
}

}  // namespace sdim_native
