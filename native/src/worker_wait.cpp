// The last wait for the threads that Python starts for one call (sdim/_workers.py).
//
// A signal handler runs between two steps of Python code, so a second Ctrl+C can pass by any `try` there before
// the threads are waited for. It does not run inside this code, which never calls PyErr_CheckSignals. As the exit
// of a `with` block it is reached on every way out of the block, and the handlers run after it has returned.
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <mutex>

#include <nanobind/nanobind.h>

namespace nb = nanobind;

namespace sdim_native {
namespace {

// What `state[k]` says about thread k, as in sdim/_workers.py: 0 when it was not started, kStarting when its start
// was called, and another value when the start returned.
constexpr char kStarting = 1;

struct WorkerWait {
    // state[k] as above, written by the caller. ended[0] tells the workers to take no more tasks. begun[k] and
    // finished[k] are written by thread k alone. All are bytearrays that keep their size. gone[k], for the threads
    // whose start returned, is a call of sdim._workers._start_checked.
    nb::object ended, state, begun, finished, gone, failures, stop;

    // Whether thread k ended without setting finished[k].
    bool is_gone(size_t k) const {
        if (at(state, k) == kStarting || k >= static_cast<size_t>(PyList_GET_SIZE(gone.ptr()))) return false;
        PyObject* said = PyObject_CallNoArgs(PyList_GET_ITEM(gone.ptr(), static_cast<Py_ssize_t>(k)));
        if (!said) {
            PyErr_WriteUnraisable(gone.ptr());
            return false;
        }
        const bool result = said == Py_None || said == Py_True;
        Py_DECREF(said);
        return result;
    }

    static char at(const nb::object& bytes, size_t k) { return PyByteArray_AS_STRING(bytes.ptr())[k]; }

    // About a millisecond. The end of this wait is a time of the clock. `sleep_for` starts over with what is left
    // after each signal, and signals that come faster than the clock's step would keep it from ever ending.
    static void pause() {
        nb::gil_scoped_release release;
        std::mutex mutex;
        std::condition_variable never;
        std::unique_lock<std::mutex> lock(mutex);
        never.wait_for(lock, std::chrono::milliseconds(1));
    }

    void wait(bool failed) const {
        PyByteArray_AS_STRING(ended.ptr())[0] = 1;
        const size_t n = static_cast<size_t>(PyByteArray_GET_SIZE(state.ptr()));
        bool running = false;
        for (size_t k = 0; k < n; ++k) running |= at(state, k) != 0 && !at(finished, k);
        if (!running) return;
        if (!stop.is_none() && (failed || PyObject_IsTrue(failures.ptr()) == 1)) {
            PyObject* done = PyObject_CallNoArgs(stop.ptr());
            if (done) Py_DECREF(done);
            else PyErr_WriteUnraisable(stop.ptr());
        }
        for (size_t k = 0; k < n; ++k) {
            if (at(state, k) == 0) continue;
            if (at(state, k) == kStarting) {  // its start raised: it may or may not exist
                const auto until = std::chrono::steady_clock::now() + std::chrono::milliseconds(100);
                while (!at(begun, k) && std::chrono::steady_clock::now() < until) pause();
                if (!at(begun, k)) continue;  // if it comes up later, it sees `ended` and does nothing
            }
            while (!at(finished, k) && !is_gone(k)) pause();
        }
    }
};

}  // namespace

void bind_worker_wait(nb::module_& m) {
    nb::class_<WorkerWait>(m, "WorkerWait")
        .def("__init__",
             [](WorkerWait* self, nb::bytearray ended, nb::bytearray state, nb::bytearray begun, nb::bytearray finished,
                nb::list gone, nb::object failures, nb::object stop) {
                 if (ended.size() < 1 || begun.size() != state.size() || finished.size() != state.size())
                     throw nb::value_error("WorkerWait: the bytearrays do not fit together");
                 new (self) WorkerWait{std::move(ended), std::move(state), std::move(begun), std::move(finished),
                                       std::move(gone), std::move(failures), std::move(stop)};
             },
             nb::arg(), nb::arg(), nb::arg(), nb::arg(), nb::arg(), nb::arg(), nb::arg().none())
        .def("__enter__", [](nb::handle) {})
        .def("__exit__",
             [](const WorkerWait& self, nb::handle type, nb::handle, nb::handle) { self.wait(!type.is_none()); },
             nb::arg().none(), nb::arg().none(), nb::arg().none());
}

}  // namespace sdim_native
