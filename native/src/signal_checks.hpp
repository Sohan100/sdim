// Ctrl+C in long work without the GIL. Private.
#pragma once

#include <nanobind/nanobind.h>

#include <chrono>

namespace sdim_native {

// Lets Ctrl+C through every now and then while the GIL is released.
class SignalChecks {
public:
    void check() {
        const auto now = std::chrono::steady_clock::now();
        if (now - last_ < std::chrono::milliseconds(50)) return;
        last_ = now;
        nanobind::gil_scoped_acquire held;
        if (PyErr_CheckSignals() != 0) throw nanobind::python_error();
    }

private:
    std::chrono::steady_clock::time_point last_ = std::chrono::steady_clock::now();
};

}  // namespace sdim_native
