// The flat arrays that hold the operations of a circuit (sdim.circuit._OperationStore), for C++ code
// that reads or fills them.  native/circuit-store.md describes the layout.
//
// The arrays are bytearrays in the slots of the Python store, so everything here needs the GIL.  A
// pointer into one is valid until Python code runs or something is appended: read it again after a call
// that can do either.
#pragma once

#include <nanobind/nanobind.h>

#include <cstdint>
#include <vector>

namespace sdim_native {

// One row: a call of add_gate or add_gates, or a loop.
struct StoreRow {
    std::int32_t gate;      // the gate id, kLoopGate for a loop, kNoGate where only the odd tuple has it
    std::int32_t head;      // index into heads (0 for a loop)
    std::int64_t end;       // end of the row's entries in qudits and targets; the start is the end before
    std::int64_t param;     // >= 0: slot in params, kNoParams: none, <= -2: block -2 - param of the
                            // terms; a loop's number of repetitions
    std::int32_t kind;      // kHasQudits, ...
    std::int32_t body;      // a loop's number of rows in its body, nested loops included; k + 1 for observable
                            // k of a Stim text, else 0
};
static_assert(sizeof(StoreRow) == 32 && alignof(StoreRow) == 8, "sdim.circuit._ROW");

constexpr std::int32_t kLoopGate = -1, kNoGate = -2;
constexpr std::int64_t kNoParams = -1;
constexpr std::int32_t kHasQudits = 1, kHasTargets = 2, kOddRow = 4, kRecordTerms = 16,
                       kSharedRounds = 8, kOwnValues = 32, kOwnLists = 64;
constexpr std::int64_t kMaxRows = 2147483647;      // a body's size is an int32

// Sets store_slots and store_class from sdim.circuit._OperationStore, if they are not set. Raises when that fails.
void configure_slots();

// The offset of a slot of the store. The first one that is read sets all of them, so no code can use one that is not
// set, whichever function a process calls first. That raises when it cannot.
class SlotOffset {
public:
    operator Py_ssize_t() const {
        if (offset_ < 0) [[unlikely]] configure_slots();
        return offset_;
    }
    void set(Py_ssize_t offset) { offset_ = offset; }
    bool same(const SlotOffset& other) const { return offset_ == other.offset_; }

private:
    Py_ssize_t offset_ = -1;
};

struct StoreSlots {
    SlotOffset rows, qudits, targets, heads, params, odd, pending, terms, term_ends, folded, open_loops, item_size, closed,
        readers, nodes, starts, covered, short_form, cache, derived, checked, exposed, lock, made, taken, bare, known_heads,
        leaves, joined, head_table, version, indexed;
};
extern StoreSlots store_slots;
extern PyObject* store_class;       // the type _OperationStore, once store_slots is set

// Sets store_slots from the type _OperationStore. False with a TypeError when a slot is missing.
bool configure_store(PyObject* type);

// The offset of a slot of a Python class, or -1 where it has none of that name.
Py_ssize_t slot_offset(PyObject* type, const char* name);

inline PyObject*& store_slot(PyObject* store, Py_ssize_t offset) {
    return *reinterpret_cast<PyObject**>(reinterpret_cast<char*>(store) + offset);
}

// The version of a store after a change, for its slot `version`. Every change of a store takes one, except the append of a single row,
// which the number of rows tells.
nanobind::object next_version(PyObject* store);

// Whether this is a store, else false with an error set. It sets store_slots, and reads the text of a store that has only that
// (_OperationStore._read_in), so the slots have their objects after it. Python code can run in it then.
bool is_other_store(PyObject* store);
inline bool is_store(PyObject* store) {
    return (reinterpret_cast<PyObject*>(Py_TYPE(store)) == store_class && store_slot(store, store_slots.rows) != nullptr)
           || is_other_store(store);
}

// Raises a TypeError for anything that is not a store. Every function that Python calls with a store begins with it.
void check_store(nanobind::handle store);

// The entries of qudits or targets. Read them only through at(), so that an entry of another size
// needs no change in the code that reads them.
class Operands {
public:
    Operands() = default;
    Operands(const char* data, Py_ssize_t bytes) : data_(data), size_(bytes / 8) {}
    std::int64_t at(std::int64_t i) const { return reinterpret_cast<const std::int64_t*>(data_)[i]; }
    std::int64_t size() const { return size_; }
    // For prefetches.
    const char* data() const { return data_; }
    // The first n operands.
    void copy(std::int64_t n, std::vector<std::int64_t>& out) const {
        const auto* first = reinterpret_cast<const std::int64_t*>(data_);
        out.assign(first, first + n);
    }

private:
    const char* data_ = nullptr;
    std::int64_t size_ = 0;
};

// The attribute of a CircuitInstruction that holds the index of an observable in its Stim text.
PyObject* stim_index_name();        // nullptr with a Python error
bool set_stim_index(PyObject* instruction, std::int64_t index);

// What a store holds now.
struct StoreView {
    const StoreRow* rows = nullptr;
    std::int64_t count = 0;         // rows
    Operands qudits, targets;
    PyObject* heads = nullptr;      // lists, borrowed
    PyObject* params = nullptr;
    // Block t of the terms is the pairs (record, coefficient) from term_ends[t - 1] to term_ends[t].
    const std::int64_t* terms = nullptr;
    const std::int64_t* term_ends = nullptr;
    std::int64_t term_blocks = 0;

    // False with a Python error for something that is not a store.
    bool read(PyObject* store);
    std::int64_t start(std::int64_t row) const { return row ? rows[row - 1].end : 0; }
};

// The head and the slot of params that a kind of call used last, tried first by its next call (-1 for none).
struct StoreHint {
    std::int64_t head = -1, slot = -1;
};

// Appends to a store. Every method returns false (or -1) with a Python error set and leaves the
// operations as they were. The store must be open: not yet turned into a list, and not read by another
// thread's Program.
class StoreWriter {
public:
    explicit StoreWriter(PyObject* store) : store_(store) {}

    // Whether rows can be appended here. If not, call the store's Python append.
    bool ready() const;

    // The index of the head of a kind of call, added if it is new. id is the gate's id, an int in
    // [0, 2**31), name the gate table's name of it, given the gate name of the call, and keys a tuple of
    // the names of its parameters, all interned. hint is an index tried first. For terms_row and
    // record_row, fixed is a tuple of the values of the parameters, None for the one made of the terms.
    std::int64_t head(PyObject* gate_data, PyObject* id, PyObject* name, PyObject* given, PyObject* keys,
                      std::int64_t hint = -1, PyObject* fixed = nullptr);

    // A slot of params that holds value: the value itself for one parameter of exact type str, int or
    // float, else a tuple of the values in the order of the head's keys.
    std::int64_t param(PyObject* value);

    // One row. targets is nullptr for a gate without them. qudits is nullptr with n = 1 for a row without
    // qudits.
    bool row(std::int64_t head, std::int32_t gate, const std::int64_t* qudits, const std::int64_t* targets,
             std::int64_t n, std::int64_t param);

    // n rows of one operand each, rows[i] with end = 1 and entry i of qudits and targets, 0 where the row has
    // none. What n calls of row with n = 1 give.
    bool append_rows(StoreRow* rows, std::int64_t n, const std::int64_t* qudits, const std::int64_t* targets,
                     std::int64_t operands);

    // One row of a reader's source line: n operations, each of which gets a params dict of its own when
    // the instructions are made, as n calls of add_gate would give. table: the slot holds a dict (a Pauli
    // table), which each of them gets a copy of too. targets is nullptr for a gate without them.
    bool line_row(std::int64_t head, std::int32_t gate, const std::int64_t* qudits, const std::int64_t* targets,
                  std::int64_t n, std::int64_t param, bool table = false);

    // The row of an add_gate or add_gates call: the arguments of head, params an exact dict with str keys
    // and the operands of row. Keeps the dict itself only when it cannot be made again from its values.
    bool call(PyObject* gate_data, PyObject* id, std::int32_t gate, PyObject* name, PyObject* given, PyObject* params,
              const std::int64_t* qudits, const std::int64_t* targets, std::int64_t n, StoreHint& hint);

    // Any other row: the tuple (qudits, targets, gate id, kind, params, gate_data, upper-case name, name)
    // that the circuit's Python code made, kept as it is.
    bool odd_row(PyObject* block);

    // A DETECTOR or LOGICAL_OBSERVABLE: the sum of coefs[i] * rec[records[i]] mod q, in any order, with
    // repeated records, zero sums and n = 0 allowed. Its head has the keys ("expr",) and fixed (None,).
    // records are lookbacks (negative). records_before is the number of measurements (M and M_X) before
    // the row, only to refuse a record that does not exist, and is not read inside a loop. The params give
    // the text that sdim.stim_io writes, with the same lookbacks.
    // body: the field of the row.
    bool terms_row(std::int64_t head, std::int32_t gate, const std::int64_t* records, const std::int64_t* coefs,
                   std::int64_t n, std::int64_t q, std::int64_t records_before, std::int32_t body = 0);

    // count rows of terms_row, one after another and with the same head, gate and records_before: row i
    // sums the lookbacks records[ends[i - 1]] to records[ends[i] - 1], with the coefficients at the same
    // places of coefs, or 1 where coefs is null.
    bool terms_rows(std::int64_t head, std::int32_t gate, const std::int64_t* records, const std::int64_t* ends,
                    std::int64_t count, std::int64_t q, std::int64_t records_before,
                    const std::int64_t* coefs = nullptr);

    // A row with one record as a parameter, the None in the head's fixed: FEEDBACK or DECISION, with the
    // operands of row. The params give the lookback, as sdim.stim_io does.
    bool record_row(std::int64_t head, std::int32_t gate, const std::int64_t* qudits, const std::int64_t* targets,
                    std::int64_t n, std::int64_t record, std::int64_t records_before);

    // A loop around the rows appended between the two calls. Loops nest.
    bool open_loop(std::int64_t repetitions);
    bool close_loop();

private:
    char* grow(Py_ssize_t offset, Py_ssize_t old_size, Py_ssize_t added);
    char* grow_slowly(Py_ssize_t offset, Py_ssize_t old_size, Py_ssize_t added);
    std::int64_t block(const std::int64_t* pairs, std::int64_t n);
    template <class Holds>
    std::int64_t recent_slot(std::int64_t head, std::int32_t gate, Holds holds) const;
    bool lookback(std::int64_t record, std::int64_t records_before) const;
    bool put(const StoreRow& row, const std::int64_t* qudits, const std::int64_t* targets, std::int64_t n);
    PyObject* store_;
};

}  // namespace sdim_native
