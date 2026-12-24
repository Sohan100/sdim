// Signals during a long call that has released the GIL.
#pragma once

#include <nanobind/nanobind.h>

#include <chrono>
#include <cstddef>

namespace sdim_native {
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
