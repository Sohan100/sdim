// Lets Ctrl+C end a run that has released the GIL.
#pragma once

#include <nanobind/nanobind.h>

#include <chrono>

namespace sdim_native {

// Python has a signal to handle, and its exception is set.
struct Interrupted {};

// Looks for signals at most every 50 ms. A thread that is not Python's main one finds none.
class SignalLook {
public:
    void operator()() {
        const auto now = std::chrono::steady_clock::now();
        if (now - looked_ < std::chrono::milliseconds(50)) return;
        looked_ = now;
        const nanobind::gil_scoped_acquire acquire;
        if (PyErr_CheckSignals() != 0) throw Interrupted{};
    }

private:
    std::chrono::steady_clock::time_point looked_ = std::chrono::steady_clock::now();
};

// Runs work() without the GIL. An interrupt becomes the Python exception that is set.
template <class Work>
void without_gil(const Work& work) {
    try {
        const nanobind::gil_scoped_release unlocked;
        work();
    } catch (const Interrupted&) {
        throw nanobind::python_error();
    }
}

}  // namespace sdim_native
