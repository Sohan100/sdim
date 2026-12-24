// The flat arrays of a circuit (circuit_store.hpp) for code that reads them without the GIL.
#pragma once

#include "circuit_store.hpp"

#include <nanobind/nanobind.h>

namespace sdim_native {

// A store whose arrays stay where they are while this lives.  An append by another thread then goes into a copy of
// them (StoreWriter::grow), so they can be read without the GIL.  Made and ended with the GIL.
class HeldStore {
public:
    explicit HeldStore(PyObject* store) {
        if (!view.read(store)) throw nanobind::python_error();
        const Py_ssize_t slots[3] = {store_slots.rows, store_slots.qudits, store_slots.targets};
        for (; held_ < 3; ++held_)
            if (PyObject_GetBuffer(store_slot(store, slots[held_]), &buffers_[held_], PyBUF_SIMPLE) < 0) {
                release();
                throw nanobind::python_error();
            }
    }
    ~HeldStore() { release(); }
    HeldStore(const HeldStore&) = delete;
    HeldStore& operator=(const HeldStore&) = delete;

    StoreView view;

private:
    void release() {
        while (held_ > 0) PyBuffer_Release(&buffers_[--held_]);
    }
    Py_buffer buffers_[3];
    int held_ = 0;
};

}  // namespace sdim_native
