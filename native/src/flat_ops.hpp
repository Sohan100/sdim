// The gates and measurements of a circuit's flat arrays (circuit_store.hpp), checked once and then read in
// place by the tableau shots: no row per operation is made, and nothing of Python is touched in a shot.
#pragma once

#include <Python.h>

#include <cstdint>
#include <vector>

namespace sdim_native {

class CircuitCore;

enum class Op : std::int32_t { pauli, h, h_inv, p, p_inv, cnot, cnot_inv, cz, cz_inv, swap, measure, measure_x, reset };

// Operations [start, end) of the operands, all with one gate. a and b are the powers of X and Z of a Pauli.
struct OpBlock {
    Op op;
    std::int32_t a, b;
    std::int64_t start, end;
};

class FlatOps {
public:
    // Reads a store of a circuit on n qudits of dimension d. False without a Python error where the
    // gate loop has to run it (or to raise its error): loops or calls that the arrays do not hold as
    // plain rows, a gate the shots do not know, a qudit out of range, a pair of equal qudits, a detector
    // whose text is not a plain sum of records or reads a record that does not exist yet.
    // needed(text) gives the records that a detector's text needs, or None.
    // `noiseless` gives false for a store with a noise gate, before anything else is read.
    // `key` is the interned string "expr", which is looked up where it is null.
    bool read(PyObject* store, std::int64_t n, std::int64_t d, PyObject* needed, bool noiseless = false, PyObject* key = nullptr);
    // The same for the operations of a noiseless circuit object, with the rounds of its loops written out in arrays of its own. False for
    // a gate that the shots do not know. Needs no GIL.
    bool read(const CircuitCore& core);
    // Whether the store still holds exactly what read saw.
    bool current(PyObject* store) const;

    FlatOps() = default;
    FlatOps(const FlatOps&) = delete;
    FlatOps& operator=(const FlatOps&) = delete;
    ~FlatOps();

    std::int64_t n = 0, d = 0;
    std::int64_t count = 0;             // operations, annotations and noise included
    std::int64_t measurements = 0;      // M, M_X and RESET
    bool noise = false;                 // whether there are noise gates, which the blocks leave out
    std::vector<OpBlock> blocks;
    // The operands. The buffers are exported, so an append replaces them in the store and these stay.
    const std::int64_t* qudits = nullptr;
    const std::int64_t* targets = nullptr;

    // The qudit of each measurement, in circuit order.
    std::vector<std::int64_t> measured() const;

    // column_liveness of these operations, made by the first shot that asks for it.
    std::vector<std::uint8_t> live;

private:
    void release();
    PyObject* rows_ = nullptr;
    Py_buffer views_[2] = {};
    Py_ssize_t row_bytes_ = 0, params_ = 0;
    // The detectors whose params are a dict, which code can edit: the slot of params and the text it had,
    // held here, so that a dict with another text is seen by the address of its string.
    struct DictText {
        std::int64_t slot;
        PyObject* text;
    };
    std::vector<DictText> dict_texts_;
    std::vector<std::int64_t> own_;     // the operands of a circuit object
};

// Whether a store has a call of a gate whose id g has gates[g] set, g < size: 1 or 0, or -1 where the
// arrays do not hold every call as a plain row. Loops need not be written out for it.
int store_has_gate(PyObject* store, const bool* gates, std::int64_t size);
// Whether one of the first `most` rows of the store is a noise gate.
bool noise_among_first(PyObject* store, std::int64_t most);

}  // namespace sdim_native
