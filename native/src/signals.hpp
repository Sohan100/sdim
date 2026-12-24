// Signals during a long call that has released the GIL, and errors dropped for a fallback.
#pragma once

#include <nanobind/nanobind.h>

#include <chrono>
#include <cstddef>

namespace sdim_native {

// For a failed call into Python that the caller answers by doing the work another way. Clears the
// error and returns true, unless it is not an Exception (KeyboardInterrupt, SystemExit, ...) or a
// signal handler raised it (see sdim._signals): then it stays set and the result is false.
inline bool drop_expected_error() {
    PyObject *type = nullptr, *value = nullptr, *traceback = nullptr;
    PyErr_Fetch(&type, &value, &traceback);
    if (type == nullptr) return true;
    bool keep = !PyErr_GivenExceptionMatches(type, PyExc_Exception);
    if (!keep) PyErr_NormalizeException(&type, &value, &traceback);
    // Without a traceback and a cause no Python frame, and so no handler, was on the way.
    PyObject* cause = keep ? nullptr : PyException_GetCause(value);
    const bool looked_at = traceback != nullptr || cause != nullptr;
    Py_XDECREF(cause);
    if (!keep && looked_at) {
        if (traceback != nullptr) PyException_SetTraceback(value, traceback);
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

namespace {

// A long call can take seconds, and Python runs no signal handler before it returns. So the call says how much work it
// does, and about every tenth of a second it lets Python handle the signals that came. Raised says that a handler
// raised, with the error of Python set.
struct Raised {};
class Signals {
public:
    // `units` is the work between two looks at the clock, a few milliseconds.
    explicit Signals(std::size_t units = std::size_t{1} << 22) : units_(units) {}
    void work(std::size_t units) {
        done_ += units;
        if (done_ >= units_) look();
    }

private:
    using Clock = std::chrono::steady_clock;
    void look() {
        done_ = 0;
        const auto now = Clock::now();
        if (now - last_ < std::chrono::milliseconds(100)) return;
        last_ = now;
        nanobind::gil_scoped_acquire locked;
        if (PyErr_CheckSignals() < 0) throw Raised{};
    }
    std::size_t units_, done_ = 0;
    Clock::time_point last_ = Clock::now();
};

}  // namespace

// Whether a handler has raised, for work without the GIL that stops by itself. The error is then set.
inline bool signalled() {
    nanobind::gil_scoped_acquire held;
    return PyErr_CheckSignals() != 0;
}

}  // namespace sdim_native
