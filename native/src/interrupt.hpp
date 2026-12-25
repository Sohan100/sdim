// Ctrl+C in a long call that has released the GIL.
#pragma once

#include <nanobind/nanobind.h>

#include <chrono>
#include <cstddef>

namespace sdim_native {

// Looks for a signal at most every 50 ms and throws what its handler raised. Call it before each solve of
// so many events. The clock is only read after some work, which grows with their square. Python runs
// handlers in the main thread only, so on another one this does nothing.
class Interrupt {
  public:
    void operator()(std::size_t events) {
        work_ += events * events + 1;
        if (work_ < 100'000) return;
        work_ = 0;
        const auto now = std::chrono::steady_clock::now();
        if (now - last_ < std::chrono::milliseconds(50)) return;
        last_ = now;
        nanobind::gil_scoped_acquire hold;
        if (PyErr_CheckSignals() != 0) throw nanobind::python_error();
    }

  private:
    std::size_t work_ = 0;
    std::chrono::steady_clock::time_point last_ = std::chrono::steady_clock::now();
};

}  // namespace sdim_native
