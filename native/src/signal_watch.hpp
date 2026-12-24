// Ctrl+C in long runs. Private.
#pragma once

#include <nanobind/nanobind.h>

#include <chrono>
#include <cstdint>

namespace sdim_native {

// Lets the signal handlers of Python run about 20 times a second. A handler that raises ends the run with its exception, a
// nanobind::python_error. Only for the thread of the call, with or without the GIL, and only where Python code may run.
class SignalWatch {
public:
    // Before work of about `ns` nanoseconds. A wrong guess only changes how often the clock is read.
    void look(std::int64_t ns) {
        if ((left_ -= ns) <= 0) read_clock();
    }

private:
#if defined(_MSC_VER) && !defined(__clang__)
    __declspec(noinline)
#else
    __attribute__((noinline, cold))
#endif
    void read_clock() {
        left_ = kBetween;
        const auto now = std::chrono::steady_clock::now();
        if (!started_) {
            started_ = true;
            last_ = now;
        }
        if (now - last_ < std::chrono::milliseconds(50)) return;
        {
            const nanobind::gil_scoped_acquire locked;
            if (PyErr_CheckSignals() != 0) throw nanobind::python_error();
        }
        last_ = std::chrono::steady_clock::now();
    }

    static constexpr std::int64_t kBetween = 1000000;
    std::int64_t left_ = kBetween;
    std::chrono::steady_clock::time_point last_;
    bool started_ = false;
};

}  // namespace sdim_native
