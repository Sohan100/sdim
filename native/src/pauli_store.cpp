// Pauli strings and the gates of a circuit, read straight from the circuit's flat arrays (circuit_store.hpp).
//
// * pauli_store_words makes the words of pauli_run.cpp in one pass, without the int64 arrays of
//   block_arrays.  The words are the same.
// * pauli_store_string takes one string through the gates as they are read, for a circuit that is used once.
// * core_words and core_string_qudits do both from a circuit object (circuit_core.hpp), for a circuit that has one. Then the
//   arrays of a circuit that has only been read from a text need not be made.
//
// Both return None or -1 for a circuit that they leave to sdim/_pauli_run.py: a gate that is not Clifford, a
// qudit out of range, parameters in an unusual form.  That code has the messages.  They run without the GIL (see
// HeldStore), and take it for a moment every few milliseconds to see whether Ctrl-C was pressed.
#include "circuit_store.hpp"
#include "core_engines.hpp"
#include "core_groups.hpp"
#include "core_parts.hpp"
#include "pauli_store.hpp"
#include "frame_events_shared.hpp"
#include "held_array.hpp"
#include "held_store.hpp"
#include "numpy_out.hpp"
#include "pauli_steps.hpp"
#include "pauli_words.hpp"

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <new>
#include <stdexcept>
#include <utility>
#include <vector>

namespace nb = nanobind;

namespace sdim_native {
namespace {

using I64 = std::int64_t;
using U64 = std::uint64_t;
using U32 = std::uint32_t;
using U8 = std::uint8_t;

#if defined(__GNUC__) || defined(__clang__)
#define SDIM_STORE_LAMBDA __attribute__((always_inline))
#else
#define SDIM_STORE_LAMBDA
#endif

constexpr I64 kPadding = 16;            // sdim._pauli_run.PADDING
constexpr I64 kFarQubits = I64{1} << 18, kAheadOps = 24;
constexpr int kIds = 36;                // gate ids, and kMul is MUL's
constexpr int kMul = kCoreMul;

enum Kind : U8 { kSkip, kOne, kTwo, kOther };

struct Kinds {
    U8 kind[kIds] = {};
    U64 two[kIds] = {};     // all ones for a two-qudit gate, so that no step branches on the gate
    constexpr Kinds() {
        for (int g = 9; g <= 13; ++g) two[g] = ~U64{0};
        for (int g = 0; g < kIds; ++g) kind[g] = g >= 1 && g <= 8 ? kOne : g >= 9 && g <= 13 ? kTwo : kOther;
        for (int g : {0, 19, 20, 21, 34, 35}) kind[g] = kSkip;
    }
};
constexpr Kinds kKinds;

Kind kind_of(std::int32_t gate) {
    return gate < 0 || gate >= kIds ? kOther : static_cast<Kind>(kKinds.kind[gate]);
}

constexpr I64 kTurn = I64{1} << 21;     // operations or rows between two looks at the signals

// Called without the GIL.  Runs the handlers of signals, and throws what they raise.
void look_at_signals() {
    nb::gil_scoped_acquire acquire;
    if (PyErr_CheckSignals() != 0) throw nb::python_error();
}

// The scalar of a MUL mod q, or 0 for one that sdim/_pauli_run.py has to look at.
U64 scalar_of(const StoreView& store, const StoreRow& row, U64 q) {
    if (row.param < 0 || row.param >= PyList_GET_SIZE(store.params) || row.head < 0 ||
        row.head >= PyList_GET_SIZE(store.heads))
        return 0;
    PyObject* value = PyList_GET_ITEM(store.params, row.param);
    if (PyDict_CheckExact(value)) {
        // Code has asked for the params of this call.
        PyObject* by_a = PyDict_GetItemString(value, "a");
        value = by_a ? by_a : PyDict_GetItemString(value, "scalar");
    } else {
        PyObject* head = PyList_GET_ITEM(store.heads, row.head);
        if (!PyTuple_Check(head) || PyTuple_GET_SIZE(head) < 5) return 0;
        PyObject* keys = PyTuple_GET_ITEM(head, 4);
        if (!PyTuple_Check(keys) || PyTuple_GET_SIZE(keys) != 1) return 0;
        PyObject* key = PyTuple_GET_ITEM(keys, 0);
        if (!PyUnicode_Check(key) || (PyUnicode_CompareWithASCIIString(key, "a") != 0 &&
                                      PyUnicode_CompareWithASCIIString(key, "scalar") != 0))
            return 0;
    }
    if (value == nullptr || !PyLong_CheckExact(value)) return 0;
    int overflow = 0;
    const long long v = PyLong_AsLongLongAndOverflow(value, &overflow);
    if (overflow != 0) return 0;
    const long long r = v % static_cast<long long>(q);
    return static_cast<U64>(r < 0 ? r + static_cast<long long>(q) : r);
}

// What a row is at q = 2, where MUL by an odd number does nothing.  Called without the GIL.
Kind kind_at_2(const StoreView& store, I64 r) {
    const std::int32_t gate = store.rows[r].gate;
    if (gate != kMul) return kind_of(gate);
    nb::gil_scoped_acquire acquire;
    return scalar_of(store, store.rows[r], 2) != 0 ? kSkip : kOther;
}

U64 inverse_mod(U64 a, U64 q) {
    I64 r0 = static_cast<I64>(q), r1 = static_cast<I64>(a), t0 = 0, t1 = 1;
    while (r1) {
        const I64 k = r0 / r1, r = r0 - k * r1, t = t0 - k * t1;
        r0 = r1, r1 = r, t0 = t1, t1 = t;
    }
    return static_cast<U64>(t0 < 0 ? t0 + static_cast<I64>(q) : t0);
}

// The (scalar, inverse) pairs of the MUL rows, in the order of their first use, and each row's pair.
struct Scalars {
    std::vector<I64> pairs;
    std::vector<std::pair<I64, I64>> rows;      // (row, pair), by row
    // Also looks at the gates and the ends of the rows.  False if the other code has to read the circuit.
    bool read(const StoreView& store, U64 q) {
        std::vector<std::pair<U64, I64>> known;     // sorted by scalar
        I64 before = 0;
        for (I64 r = 0; r < store.count; ++r) {
            const StoreRow& row = store.rows[r];
            if (row.end < before || (row.gate != kMul && kind_of(row.gate) == kOther)) return false;
            before = row.end;
            if (row.gate != kMul) continue;
            const U64 c = scalar_of(store, store.rows[r], q);
            if (c == 0) return false;
            auto at = std::lower_bound(known.begin(), known.end(), std::pair<U64, I64>{c, 0});
            if (at == known.end() || at->first != c) {
                at = known.insert(at, {c, static_cast<I64>(pairs.size() / 2)});
                pairs.push_back(static_cast<I64>(c));
                pairs.push_back(static_cast<I64>(inverse_mod(c, q)));
            }
            rows.emplace_back(r, at->second);
        }
        return true;
    }
    U64 of(I64 row) const {
        return static_cast<U64>(std::lower_bound(rows.begin(), rows.end(), std::pair<I64, I64>{row, 0})->second);
    }
};

struct Free {
    void operator()(void* p) const { std::free(p); }
};

// A bytearray of these bytes, or with nullptr of any.
nb::object byte_array(const void* from, I64 size) {
    PyObject* made = PyByteArray_FromStringAndSize(static_cast<const char*>(from), static_cast<Py_ssize_t>(size));
    if (made == nullptr) throw nb::python_error();
    return nb::steal(made);
}

// Words in memory that is only touched where it is used.
struct Words {
    static constexpr I64 kCopied = 1 << 15;     // up to this many a copy is cheaper than an array with an owner
    std::unique_ptr<U64, Free> data;
    I64 count = 0, room = 0;
    void grow(I64 more) {
        if (count + more + kPadding <= room) return;
        room = std::max(2 * room, count + more + kPadding);
        void* p = std::realloc(data.get(), static_cast<std::size_t>(room) * 8);
        if (p == nullptr) throw std::bad_alloc();
        static_cast<void>(data.release());
        data.reset(static_cast<U64*>(p));
    }
    // A bytearray, for np.frombuffer, or an array. The first array that C++ makes in a process takes 50 us.
    nb::object array() {
        std::memset(data.get() + count, 0, kPadding * 8);
        if (count <= kCopied) return byte_array(data.get(), (count + kPadding) * 8);
        void* p = std::realloc(data.get(), static_cast<std::size_t>(count + kPadding) * 8);
        if (p != nullptr) {
            static_cast<void>(data.release());
            data.reset(static_cast<U64*>(p));
        }
        nb::capsule owner(data.get(), [](void* q) noexcept { std::free(q); });
        U64* words = data.release();
        return nb::cast(nb::ndarray<nb::numpy, U64, nb::ndim<1>>(words, {static_cast<std::size_t>(count + kPadding)},
                                                                 owner));
    }
};

// What a gate does to the classes c_a and c_b of its qubits.  A two-qubit gate makes a word of c_a and
// before[c_b] and leaves the classes 0 and after.  A one-qubit gate has b = a and writes c_a last.
struct ClassSteps {
    struct Gate {
        alignas(128) U8 a[32];
        U8 before[32], b[32];
        U64 two;            // Kinds::two
    };
    Gate of[13];
    explicit ClassSteps(const U8* compose) {
        for (int g = 0; g < 13; ++g) {
            of[g].two = kKinds.two[g];
            for (int c = 0; c < 32; ++c) {
                const bool two = g >= 9, turn = g >= 11;
                of[g].a[c] = two ? U8{0} : g >= 1 ? compose[32 * g + c] : static_cast<U8>(c);
                of[g].before[c] = turn ? compose[32 * 5 + c] : static_cast<U8>(c);
                of[g].b[c] = !two ? static_cast<U8>(c) : turn ? compose[32 * 5] : U8{0};
            }
        }
    }
};

// Asks for the 8 rows and 8 operands that come a few hundred steps after row r and operation i, or before them
// (Way = -1).  A circuit that was just made is in main memory, and the processor alone does not read three arrays
// far enough ahead.
template <int Way>
SDIM_FE_INLINE void read_ahead(const StoreView& store, I64 r, I64 i) {
    constexpr I64 kRows = 96, kOperands = 128;
    // A prefetch of any address is allowed.
    const auto at = [](const void* base, I64 bytes) SDIM_STORE_LAMBDA {
        return reinterpret_cast<const char*>(reinterpret_cast<std::uintptr_t>(base) +
                                             static_cast<std::uintptr_t>(bytes));
    };
    for (I64 k = 0; k < 8; k += 2) SDIM_FE_PREFETCH(at(store.rows, 32 * (r + k + Way * kRows)));
    SDIM_FE_PREFETCH(at(store.qudits.data(), 8 * (i + Way * kOperands)));
    SDIM_FE_PREFETCH(at(store.targets.data(), 8 * (i + Way * kOperands)));
}

// Whether a = b for a two-qudit gate, without a branch on `two`, which no processor can predict.
SDIM_FE_INLINE bool same_two(U64 a, U64 b, U64 two) { return ((((a ^ b) - 1) >> 63) & two) != 0; }

SDIM_FE_INLINE bool wrong(U64 a, U64 b, U64 raw, U64 n, U64 two) {
    return (a >= n) | (b >= n) | same_two(a, raw, two);
}

bool qubit_words(const StoreView& store, U64 n, const U8* compose, Words& out, U8* const last) {
    const ClassSteps steps(compose);
    const StoreRow* const rows = store.rows;
    const Operands qudits = store.qudits, targets = store.targets;
    const I64 size = store.count ? rows[store.count - 1].end : 0;
    U64* words = nullptr;
    I64 count = 0;
    // One operation of a gate that is not SWAP.  False if it has a wrong qubit.  Nothing branches on the gate.
    const auto step = [&](I64 i, const ClassSteps::Gate& gate) SDIM_STORE_LAMBDA {
        const U64 a = static_cast<U64>(qudits.at(i)), raw = static_cast<U64>(targets.at(i)), two = gate.two;
        const U64 b = a ^ ((a ^ raw) & two);
        if (SDIM_FE_UNLIKELY(a >= n) || SDIM_FE_UNLIKELY(b >= n)) return false;
        if (SDIM_FE_UNLIKELY(same_two(a, raw, two))) return false;
        const U64 ca = last[a], cb = last[b];
        words[count] = ca | U64{gate.before[cb]} << 5 | a << 10 | b << 37;
        count -= static_cast<I64>(two);
        last[b] = gate.b[cb];
        last[a] = gate.a[ca];
        return true;
    };
    constexpr I64 kBlock = 8;
    I64 i = 0, next_look = kTurn;
    for (I64 r = 0; r < store.count;) {
        if (SDIM_FE_UNLIKELY(r >= next_look)) {
            look_at_signals();
            next_look = r + kTurn;
        }
        if (r % kBlock == 0) {
            read_ahead<1>(store, r, i);
            // Most circuits have one operation in each row.
            bool single = r + kBlock <= store.count && i + kBlock <= size;
            for (I64 k = 0; single && k < kBlock; ++k)
                single = static_cast<U32>(rows[r + k].gate) - 1 < 12 && rows[r + k].end == i + k + 1;
            if (SDIM_FE_LIKELY(single)) {
                out.count = count;
                out.grow(kBlock);
                words = out.data.get();
                for (I64 k = 0; k < kBlock; ++k)
                    if (SDIM_FE_UNLIKELY(!step(i + k, steps.of[static_cast<U32>(rows[r + k].gate)]))) return false;
                i += kBlock;
                r += kBlock;
                continue;
            }
        }
        const std::int32_t gate = rows[r].gate;
        const I64 end = rows[r].end;
        const Kind kind = kind_at_2(store, r);
        if (kind == kOther || end < i || end > size) return false;
        ++r;
        if (kind == kSkip) {
            i = end;
            continue;
        }
        out.count = count;
        out.grow((gate == 13 ? 3 : 1) * (end - i));
        words = out.data.get();
        for (; i < end; ++i) {
            if (!step(i, steps.of[gate == 13 ? 9 : gate])) return false;
            if (gate == 13) {
                const U64 a = static_cast<U64>(qudits.at(i)), b = static_cast<U64>(targets.at(i));
                words[count++] = b << 10 | a << 37;
                words[count++] = a << 10 | b << 37;
            }
        }
    }
    out.count = count;
    out.grow(0);
    return true;
}

// The operations first .. end as words, from the row that holds the first one.
struct QuditPacker {
    const StoreView& store;
    const Scalars& scalars;
    U64 n;
    bool pack(I64 row, I64 first, I64 end, U64* words, I64& count) const {
        for (I64 i = first; i < end; ++row) {
            if (row % 8 == 0) read_ahead<1>(store, row, i);
            const std::int32_t gate = store.rows[row].gate;
            const I64 stop = std::min(end, store.rows[row].end);
            const bool mul = gate == kMul;
            const Kind kind = mul ? kOne : kind_of(gate);
            if (kind == kOther) return false;
            if (kind == kSkip) {
                i = std::max(i, stop);
                continue;
            }
            const U64 two = kKinds.two[gate], number = mul ? 13 : static_cast<U64>(gate - 1);
            const U64 pair = mul ? scalars.of(row) : 0;
            for (; i < stop; ++i) {
                const U64 a = static_cast<U64>(store.qudits.at(i)), raw = static_cast<U64>(store.targets.at(i));
                const U64 b = a ^ ((a ^ raw) & two);
                if (SDIM_FE_UNLIKELY(wrong(a, b, raw, n, two))) return false;
                words[count++] = number | a << 4 | (mul ? pair : b) << 34;
            }
        }
        return true;
    }
};

// The words of a circuit object, in the order in which it runs, with its loops written out.
class CoreWords {
public:
    Words words;
    std::vector<I64> pairs;             // q > 2, as in Scalars

    // False for a circuit that the other code has to read, which also has the messages. Called without the GIL. `parts` is that
    // of read_loops at q = 2. There `last` is zero for each qubit and gets the classes after the words.
    bool make(const CircuitCore& core, const core_parts::Parts* parts, U8* last, Isa isa) {
        const U64 q = static_cast<U64>(core.dimension());
        if (core.in_loop() || core.totals().operations > kMost) return false;
        bool loops = false;
        for (const CoreKind& kind : core.kinds()) {
            const std::int32_t g = kind.gate;
            const bool one = g >= 1 && g <= 8 && kind.shape == CoreShape::one, two = g >= 9 && g <= 13 && kind.shape == CoreShape::two;
            const bool mul = g == kMul && kind.shape == CoreShape::one && kind.factor != 0;
            loops = loops || kind.shape == CoreShape::loop;
            if (two && g == 13) most_ = 3;
            if (one || two || (mul && q > 2)) gates_.push_back(g);
            else if (kind.shape == CoreShape::loop || mul || kind_of(g) == kSkip) gates_.push_back(kNothing);
            else return false;
        }
        // At q = 2 a gate on two qubits has a word, or three for a SWAP. Each has two words of the object for one operation. This is
        // only an estimate, and the loops ask for more where they need it.
        const I64 pairs_of_words = std::max<I64>(0, core.word_count() - core.totals().operations);
        const I64 written = core.totals().operations;
        if (loops && q == 2 && written <= I64{1} << 22) words.grow(most_ * written + 1);      // memory that isn't used costs nothing
        if (!loops) words.grow(q > 2 ? core.word_count() : most_ * (pairs_of_words + core_groups::kGroup * core_groups::kWide) + 1);
        if (q == 2) {
            last_ = last;
            const ClassSteps steps(qubit_classes().compose);
            const core_groups::Rows rows(core);
            const core_groups::GroupReader reader(rows, isa == Isa::avx512);
            const auto run_rows = [&](I64 r, I64 end) SDIM_STORE_LAMBDA {
                core_groups::Group group;
                for (; end - r >= core_groups::kGroup; r += core_groups::kGroup) {
                    reader.ahead<false>(r);
                    if (reader.read(r, group)) qubit_group(group.gate, group.pair, group.count, steps);
                    else qubit_rows(core, r, r + core_groups::kGroup, steps);
                }
                if (r < end) qubit_rows(core, r, end, steps);
            };
            if (!loops) {
                in_parts(0, core.rows(), run_rows);
            } else {
                if (parts->refused) return false;
                core_parts::run_parts<false>(parts->list, [&](const core_parts::Part& part) {
                    if (part.type == core_parts::Part::rows) in_parts(part.first, part.end, run_rows);
                    else in_parts(part.first, part.end, [&](I64 first, I64 end) {
                        qubit_group(parts->gate.data() + first, parts->pair.data() + first, end - first, steps);
                    });
                    return true;
                });
            }
        } else {
            pair_of_.assign(core.kinds().size(), -1);
            if (loops) qudit_loops(core);
            else in_parts(0, core.rows(), [&](I64 r, I64 end) { qudit_rows(core, r, end); });
        }
        words.grow(0);
        return true;
    }

private:
    static constexpr std::int32_t kNothing = -1;
    static constexpr I64 kMost = I64{1} << 27;      // operations that are written out here
    std::vector<std::int32_t> gates_;               // by kind
    std::vector<I64> pair_of_;                      // by kind, the row of `pairs` of a MUL
    I64 since_ = 0, most_ = 1;         // words of a gate on two qubits
    U8* last_ = nullptr;

    // rows(first, end) for rows without a loop, in parts, so that a signal doesn't wait.
    template <class Rows>
    static void in_parts(I64 first, I64 end, const Rows& rows) {
        constexpr I64 kPart = 1 << 12;
        for (; first < end; first += kPart) rows(first, std::min(end, first + kPart));
    }

    // Writes the loops of a circuit at q > 2. A round has the same words each time, so they are made once and copied.
    void qudit_loops(const CircuitCore& core) {
        struct Open {
            I64 end, rounds, from;
        };
        std::vector<Open> open;
        I64 row = 0;
        while (true) {
            while (!open.empty() && row == open.back().end) {
                const Open done = open.back();
                open.pop_back();
                const I64 size = words.count - done.from;
                if (size > 0) copy_words(done.from, size, done.rounds - 1);
            }
            if (row >= core.rows()) return;
            const I64 body = core.body(row);
            if (body < 0) {
                const I64 stop = open.empty() ? core.rows() : open.back().end, first = row;
                while (row < stop && core.body(row) < 0) ++row;
                in_parts(first, row, [&](I64 r, I64 end) { qudit_rows(core, r, end); });
            } else if (body == 0 || core.rounds(row) <= 0) {
                row += 1 + body;
            } else {
                open.push_back({row + 1 + body, core.rounds(row), words.count});
                ++row;
            }
        }
    }

    // Adds the `size` words from `from` on, the last ones there are, `times` more times.
    void copy_words(I64 from, I64 size, I64 times) {
        constexpr I64 kPart = 1 << 16;
        for (I64 left = size * times; left > 0;) {
            // Twice as much from round to round, as what was copied before repeats too.
            const I64 part = std::min({left, words.count - from, std::max(size, kPart / size * size)});
            words.grow(part);
            std::memcpy(words.data.get() + words.count, words.data.get() + from, static_cast<std::size_t>(part) * 8);
            words.count += part;
            left -= part;
            look(part);
        }
    }

    void look(I64 steps) {
        since_ += steps;
        if (SDIM_FE_LIKELY(since_ < kTurn)) return;
        since_ = 0;
        look_at_signals();
    }

    // The same as qubit_rows for a group of operations.
    void qubit_group(const U32* const gates, const U64* const pairs, const I64 operations, const ClassSteps& steps) {
        words.grow(most_ * operations + 1);
        look(operations);
        U64* const to = words.data.get() + words.count;
        U8* const classes = last_;
        I64 count = 0;
        for (I64 i = 0; i < operations; ++i) {
            const U64 pair = pairs[i], a = static_cast<U32>(pair), b = pair >> 32;
            const bool swap = gates[i] == 16 * 13;
            const ClassSteps::Gate& step = steps.of[swap ? 9 : gates[i] / 16];
            const U64 ca = classes[a], cb = classes[b];
            to[count] = ca | U64{step.before[cb]} << 5 | a << 10 | b << 37;
            count -= static_cast<I64>(step.two);
            classes[b] = step.b[cb];
            classes[a] = step.a[ca];
            if (SDIM_FE_UNLIKELY(swap)) {
                to[count++] = b << 10 | a << 37;
                to[count++] = a << 10 | b << 37;
            }
        }
        words.count += count;
    }

    // Rows that follow each other, none of them a loop. The object has checked its qubits. What the loops use is in variables of
    // their own, as a write of a byte could change any member.
    void qubit_rows(const CircuitCore& core, I64 first, I64 end, const ClassSteps& steps) {
        const std::int32_t *w = core.words() + core.start(first), *const gates = gates_.data();
        const I64 size = core.end(end - 1) - core.start(first);
        words.grow(most_ * (size / 2) + 1);
        look(size + end - first);
        U64* const to = words.data.get();
        U8* const classes = last_;
        I64 count = words.count;
        for (I64 r = first; r < end; ++r) {
            const std::int32_t gate = gates[core.kind_of(r)];
            const std::int32_t* const stop = core.words() + core.end(r);
            if (gate == kNothing) {
                w = stop;
                continue;
            }
            const bool swap = gate == 13;
            const ClassSteps::Gate& step = steps.of[swap ? 9 : gate];
            const U64 two = step.two;
            for (; w < stop; w += 1 + (two & 1)) {
                const U64 a = static_cast<U32>(w[0]), b = static_cast<U32>(w[two & 1]);
                const U64 ca = classes[a], cb = classes[b];
                to[count] = ca | U64{step.before[cb]} << 5 | a << 10 | b << 37;
                count -= static_cast<I64>(two);
                classes[b] = step.b[cb];
                classes[a] = step.a[ca];
                if (SDIM_FE_UNLIKELY(swap)) {
                    to[count++] = b << 10 | a << 37;
                    to[count++] = a << 10 | b << 37;
                }
            }
        }
        words.count = count;
    }

    void qudit_rows(const CircuitCore& core, I64 first, I64 end) {
        const std::int32_t* w = core.words() + core.start(first);
        const I64 size = core.end(end - 1) - core.start(first);
        words.grow(size);
        look(size + end - first);
        U64* const to = words.data.get();
        I64 count = words.count;
        for (I64 r = first; r < end; ++r) {
            const std::int32_t gate = gates_[static_cast<std::size_t>(core.kind_of(r))];
            const std::int32_t* const stop = core.words() + core.end(r);
            if (gate == kNothing) {
                w = stop;
                continue;
            }
            const bool mul = gate == kMul;
            const U64 two = kKinds.two[gate] & 1, number = mul ? 13 : static_cast<U64>(gate - 1);
            const U64 pair = mul ? pair_of(core, r) : 0;
            for (; w < stop; w += 1 + two) {
                const U64 a = static_cast<U32>(w[0]), b = static_cast<U32>(w[two]);
                to[count++] = number | a << 4 | (mul ? pair : b) << 34;
            }
        }
        words.count = count;
    }

    U64 pair_of(const CircuitCore& core, I64 r) {
        I64& known = pair_of_[static_cast<std::size_t>(core.kind_of(r))];
        if (known < 0) {
            // Kinds that differ elsewhere can have the same scalar.
            const I64 factor = core.kind(r).factor, size = static_cast<I64>(pairs.size() / 2);
            for (known = 0; known < size && pairs[static_cast<std::size_t>(2 * known)] != factor;) ++known;
            if (known == size) pairs.insert(pairs.end(), {factor, I64{core.kind(r).inverse}});
        }
        return static_cast<U64>(known);
    }
};

nb::object scalar_array(const std::vector<I64>& pairs) {
    I64* copy = new I64[pairs.size() + 1];
    std::copy(pairs.begin(), pairs.end(), copy);
    nb::capsule owner(copy, [](void* p) noexcept { delete[] static_cast<I64*>(p); });
    return nb::cast(nb::ndarray<nb::numpy, I64, nb::ndim<2>>(copy, {pairs.size() / 2, 2}, owner));
}

template <class T>
using In = HeldArray<const T>;
template <class T>
using InOut = HeldArray<T>;
using State = HeldArray<U32, 2, 2>;

// (words, count), or None.  last is zeros, and is not to be used after None.
nb::object qubit_words_of(nb::handle from, U8* const classes, const U64 n) {
    const HeldStore held(from.ptr());
    const StoreView& store = held.view;
    Words words;
    bool good = false;
    {
        const U8* const table = qubit_classes().compose;
        nb::gil_scoped_release release;
        good = qubit_words(store, n, table, words, classes);
    }
    if (!good) return nb::none();
    const I64 count = words.count;
    return nb::make_tuple(words.array(), count);
}

nb::object store_words_qubits(nb::handle store, InOut<U8> last) {
    check_store(store);
    return qubit_words_of(store, last.data(), last.shape(0));
}

// (words, count, scalars), or None.
nb::object store_words_qudits(nb::handle circuit, I64 n, I64 q) {
    const HeldStore held(circuit.ptr());
    const StoreView& store = held.view;
    Scalars scalars;
    if (n < 0 || q < 3 || q >= I64{1} << 31 || !scalars.read(store, static_cast<U64>(q)))
        return nb::none();
    Words words;
    const I64 size = store.count ? store.rows[store.count - 1].end : 0;
    words.grow(size);
    bool good = true;
    {
        const QuditPacker packer{store, scalars, static_cast<U64>(n)};
        nb::gil_scoped_release release;
        I64 row = 0;
        for (I64 first = 0; good && first < size; first += kTurn) {
            if (first) look_at_signals();
            while (store.rows[row].end <= first) ++row;
            good = packer.pack(row, first, std::min(size, first + kTurn), words.data.get(), words.count);
        }
    }
    if (!good) return nb::none();
    const I64 count = words.count;
    return nb::make_tuple(words.array(), count, scalar_array(scalars.pairs));
}

// The phase that the string gains, or -1.
template <bool Inverse, bool Far>
I64 string_qubits(const StoreView& store, U64 n, U8* const state) {
    // Copies, which the writes of bytes to the state cannot change.
    const StoreRow* const rows = store.rows;
    const Operands qudits = store.qudits, targets = store.targets;
    const auto& steps = kSteps.of[Inverse];
    const I64 count = store.count, size = count ? rows[count - 1].end : 0;
    U64 phase = 0;
    // One operation.  False if it has a wrong qubit.
    const auto step = [&](I64 i, const GateSteps& gate) SDIM_STORE_LAMBDA {
        if constexpr (Far) {
            const I64 next = Inverse ? i - kAheadOps : i + kAheadOps;
            if (next >= 0 && next < size) {
                // A prefetch of any address is allowed.
                const auto base = reinterpret_cast<std::uintptr_t>(state);
                SDIM_FE_PREFETCH(reinterpret_cast<const char*>(base + static_cast<U64>(qudits.at(next))));
                SDIM_FE_PREFETCH(reinterpret_cast<const char*>(base + static_cast<U64>(targets.at(next))));
            }
        }
        const U64 a = static_cast<U64>(qudits.at(i)), raw = static_cast<U64>(targets.at(i)), two = gate.two;
        const U64 b = a ^ ((a ^ raw) & two);
        if (SDIM_FE_UNLIKELY(a >= n) || SDIM_FE_UNLIKELY(b >= n)) return false;
        if (SDIM_FE_UNLIKELY(same_two(a, raw, two))) return false;
        const U32 t = gate.step[state[a] + 4 * U64{state[b]}];
        // With b = a the second byte is the old state, and the new one is written over it.
        state[b] = static_cast<U8>(t >> 8);
        state[a] = static_cast<U8>(t);
        phase += t >> 16;
        return true;
    };
    // Row r, whose operations start at first.  False if the circuit is left to the other code.
    const auto row = [&](I64 r, I64 first) {
        const Kind kind = kind_at_2(store, r);
        const I64 end = rows[r].end;
        if (kind == kOther || first < 0 || first > end || end > size) return false;
        if (kind == kSkip) return true;
        const GateSteps& gate = steps[rows[r].gate];
        for (I64 j = first; j < end; ++j)
            if (!step(Inverse ? first + end - 1 - j : j, gate)) return false;
        return true;
    };
    constexpr I64 kBlock = 8;
    I64 next_look = kTurn;
    for (I64 done = 0; done < count;) {
        if (SDIM_FE_UNLIKELY(done >= next_look)) {
            look_at_signals();
            next_look = done + kTurn;
        }
        const I64 block = std::min(kBlock, count - done), low = Inverse ? count - done - block : done;
        const I64 first = low ? rows[low - 1].end : 0;
        read_ahead<Inverse ? -1 : 1>(store, low, first);
        done += block;
        // Most circuits have one operation in each row.
        bool single = block == kBlock && first >= 0 && first + kBlock <= size;
        for (I64 k = 0; single && k < kBlock; ++k)
            single = static_cast<U32>(rows[low + k].gate) - 1 < 13 && rows[low + k].end == first + k + 1;
        if (SDIM_FE_LIKELY(single)) {
            bool good = true;
            for (I64 k = 0; good && k < kBlock; ++k) {
                const I64 at = Inverse ? kBlock - 1 - k : k;
                good = step(first + at, steps[static_cast<U32>(rows[low + at].gate)]);
            }
            if (SDIM_FE_UNLIKELY(!good)) return -1;
            continue;
        }
        for (I64 k = 0; k < block; ++k) {
            const I64 r = low + (Inverse ? block - 1 - k : k);
            if (!row(r, r ? rows[r - 1].end : 0)) return -1;
        }
    }
    return static_cast<I64>(phase & 3);
}

}  // namespace

// One string, x + 2 z of each qubit, through the circuit in place.  After -1 the state is not to be used.  With
// letters the phases are those in front of the letters I, X, Y and Z, where Y = i X Z.
I64 store_string_qubits(nb::handle from, HeldArray<U8> state, bool inverse, bool letters) {
    const HeldStore held(from.ptr());
    const StoreView& store = held.view;
    const U64 n = state.shape(0);
    U8* s = state.data();
    U8 all = 0;
    for (U64 a = 0; a < n; ++a) all |= s[a];
    if (all > 3) throw std::invalid_argument("the state of a qubit is 0, 1, 2 or 3");
    const bool far = static_cast<I64>(n) >= kFarQubits;
    nb::gil_scoped_release release;
    const auto count_y = [&] {
        U64 found = 0;
        for (U64 a = 0; letters && a < n; ++a) found += s[a] == 3;
        return static_cast<I64>(found);
    };
    const I64 before = count_y();
    const I64 phase =
        inverse ? far ? string_qubits<true, true>(store, n, s) : string_qubits<true, false>(store, n, s)
                : far ? string_qubits<false, true>(store, n, s) : string_qubits<false, false>(store, n, s);
    return phase < 0 ? phase : (phase + before - count_y()) & 3;
}

// The same at q > 2 for the pairs (x, z), through words that are made a few thousand at a time.
I64 store_string_qudits(nb::handle from, HeldArray<U32, 2, 2> state, I64 q, bool inverse) {
    constexpr I64 kBlock = 2048;
    const HeldStore held(from.ptr());
    const StoreView& store = held.view;
    const I64 n = static_cast<I64>(state.shape(0));
    Scalars scalars;
    if (q < 3 || q >= I64{1} << 31 || !scalars.read(store, static_cast<U64>(q))) return -1;
    for (I64 a = 0; a < 2 * n; ++a)
        if (state.data()[a] >= q) throw std::invalid_argument("the state must be reduced mod q");
    const I64 size = store.count ? store.rows[store.count - 1].end : 0;
    const QuditPacker packer{store, scalars, static_cast<U64>(n)};
    U64 words[kBlock + kPadding] = {};
    U64 phase = 0;
    U32* const values = state.data();
    nb::gil_scoped_release release;
    I64 row = inverse ? store.count - 1 : 0;
    for (I64 done = 0; done < size;) {
        if (done && done % kTurn == 0) look_at_signals();
        const I64 step = std::min(kBlock, size - done), first = inverse ? size - done - step : done;
        if (inverse)
            while (store.start(row) > first) --row;
        else
            while (store.rows[row].end <= first) ++row;
        I64 count = 0;
        if (!packer.pack(row, first, first + step, words, count)) return -1;
        std::fill_n(words + count, kPadding, U64{0});
        phase += run_qudit_words(words, count, scalars.pairs.data(), values, n, static_cast<U32>(q), inverse);
        done += step;
    }
    return static_cast<I64>(phase % static_cast<U64>(q));
}

namespace {

// sdim._pauli_run._qubit_tables: (compose, table, table_inv, last, last_inv), in microseconds where Python takes half
// a millisecond, which a process that asks for one circuit sees.
nb::object class_tables() {
    const QubitClasses& classes = qubit_classes();
    std::vector<U8> table(32 * 32 * 16), table_inv(32 * 32 * 16);
    const std::size_t k = static_cast<std::size_t>(classes.count);
    for (std::size_t cb = 0; cb < k; ++cb)
        for (std::size_t ca = 0; ca < k; ++ca)
            for (U32 s = 0; s < 16; ++s) {
                const U32 a = classes.last[4 * ca + (s & 3)], b = classes.last[4 * cb + (s >> 2)];
                const U32 u = kSteps.of[0][9].step[(a & 3) | (b & 3) << 2];
                const U32 now = (u & 3) | (u >> 8 & 3) << 2, phase = ((a >> 2) + (b >> 2)) & 3;
                const std::size_t row = 16 * (ca + 32 * cb);
                table[row + s] = static_cast<U8>(now | phase << 4);
                table_inv[row + now] = static_cast<U8>(s | ((0 - phase) & 3) << 4);
            }
    const auto array = [](const auto& values) {
        return numpy_array(std::vector<U8>(std::begin(values), std::end(values)));
    };
    return nb::make_tuple(array(classes.compose), numpy_array(std::move(table)), numpy_array(std::move(table_inv)),
                          array(classes.last), array(classes.last_inv));
}

QubitClasses make_classes() {
    QubitClasses made;
    // The classes as actions, for s the new s + 4 phase in four bits each, in the order in which they are found.
    U32 classes[32] = {0x3210};
    int count = 1;
    for (int c = 0; c < count; ++c) {
        for (std::size_t g = 1; g <= 8; ++g) {
            U32 image = 0;
            for (int s = 0; s < 4; ++s) {
                const U32 t = classes[c] >> (4 * s) & 15, u = kSteps.of[0][g].step[t & 3];
                image |= ((u & 3) | (((t >> 2) + (u >> 16)) & 3) << 2) << (4 * s);
            }
            const int found = static_cast<int>(std::find(classes, classes + count, image) - classes);
            if (found == count) classes[count++] = image;
            made.compose[32 * g + static_cast<std::size_t>(c)] = static_cast<U8>(found);
        }
        for (U32 s = 0; s < 4; ++s) {
            const U32 t = classes[c] >> (4 * s) & 15;
            made.last[4 * static_cast<U32>(c) + s] = static_cast<U8>(t);
            made.last_inv[4 * static_cast<U32>(c) + (t & 3)] = static_cast<U8>(s | ((0 - (t >> 2)) & 3) << 2);
        }
    }
    made.count = count;
    return made;
}

}  // namespace

nb::object store_words(nb::handle store, I64 n, I64 q) {
    if (n < 0) return nb::none();
    if (q > 2) {
        const nb::object made = store_words_qudits(store, n, q);
        return made.is_none() ? made : nb::object(nb::make_tuple(made[0], made[1], nb::none(), made[2]));
    }
    const nb::object last = byte_array(nullptr, n);
    U8* const classes = reinterpret_cast<U8*>(PyByteArray_AS_STRING(last.ptr()));
    std::fill_n(classes, n, U8{0});
    const nb::object made = qubit_words_of(store, classes, static_cast<U64>(n));
    return made.is_none() ? made : nb::object(nb::make_tuple(made[0], made[1], last, nb::none()));
}

nb::object core_words(const CircuitCore& core, const core_parts::Parts* parts, Isa isa) {
    const bool qubits = core.dimension() == 2;
    const nb::object last = qubits ? byte_array(nullptr, core.qudits()) : nb::none();
    U8* const classes = qubits ? reinterpret_cast<U8*>(PyByteArray_AS_STRING(last.ptr())) : nullptr;
    CoreWords made;
    bool good = false;
    {
        if (qubits) qubit_classes();        // made with the GIL, as a fork in the middle would leave the child waiting
        nb::gil_scoped_release release;     // nobody else has `last` yet
        if (qubits) std::fill_n(classes, core.qudits(), U8{0});
        good = made.make(core, parts, classes, isa);
    }
    if (!good) return nb::none();
    const I64 count = made.words.count;
    return nb::make_tuple(made.words.array(), count, last, qubits ? nb::none() : scalar_array(made.pairs));
}

I64 core_string_qudits(const CircuitCore& core, U32* state, bool inverse) {
    CoreWords made;
    if (!made.make(core, nullptr, nullptr, Isa::scalar)) return -1;
    const U64* const words = made.words.data.get();
    std::memset(made.words.data.get() + made.words.count, 0, kPadding * 8);
    const I64 count = made.words.count;
    U64 phase = 0;
    for (I64 done = 0; done < count; done += kTurn) {
        if (done) look_at_signals();
        const I64 step = std::min(kTurn, count - done), first = inverse ? count - done - step : done;
        phase += run_qudit_words(words + first, step, made.pairs.data(), state, core.qudits(), static_cast<U32>(core.dimension()), inverse);
    }
    return static_cast<I64>(phase % static_cast<U64>(core.dimension()));
}

const QubitClasses& qubit_classes() {
    static const QubitClasses classes = make_classes();
    return classes;
}

void bind_pauli_store(nb::module_& m) {
    m.def("pauli_class_tables", &class_tables);
    m.def("pauli_store_words_qubits", &store_words_qubits);
    m.def("pauli_store_words_qudits", &store_words_qudits);
    m.def("pauli_store_string_qubits", &store_string_qubits);
    m.def("pauli_store_string_qudits", &store_string_qudits);
}

}  // namespace sdim_native
