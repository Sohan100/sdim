// The native twin of rewrite() in sdim/_feedback_rewrite.py, over the flat arrays of a circuit's calls.
// It takes only what it can rewrite: for anything else, an invalid circuit too, it returns None, and the
// Python pass then does the work and words the errors.

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <queue>
#include <utility>
#include <vector>

#include "lengths.hpp"

namespace nb = nanobind;

namespace sdim_native {
namespace {

using I64 = std::int64_t;
using In = nb::ndarray<const I64, nb::ndim<1>, nb::c_contig, nb::device::cpu>;

constexpr I64 kIdentity = 0, kM = 14, kMX = 15, kReset = 16, kN2 = 18, kLastGate = 22;
// The calls that the rewrite adds, in the order of the caller's heads.
enum Added : I64 { AddReset, AddCnot, AddCnotInv, AddCz, AddCzInv, AddH, AddHInv };

inline bool two_qudit(I64 gate) { return (gate >= 9 && gate <= 13) || gate == kN2; }
inline bool acts(I64 gate) { return (gate >= 1 && gate <= kN2) || gate == kLastGate; }

struct Feedback {
    I64 record, qudit;
    int x, z;
};

nb::object array_of(std::vector<I64>&& values) {
    auto* held = new std::vector<I64>(std::move(values));
    nb::capsule owner(held, [](void* p) noexcept { delete static_cast<std::vector<I64>*>(p); });
    return nb::cast(nb::ndarray<nb::numpy, I64, nb::ndim<1>>(held->data(), {held->size()}, owner));
}

// The rows of the rewritten circuit as they are made.  source >= 0 is the call a row comes from, and
// -1 - a is the added call a.
struct Out {
    std::vector<I64> source, ends, qudits, targets, ir_rows, kept;
    I64 open = -1;      // the call whose operations the last row is still taking

    void copy(I64 call, I64 qudit, I64 target, I64 row) {
        qudits.push_back(qudit);
        targets.push_back(target);
        ir_rows.push_back(row);
        if (open == call) {
            ++ends.back();
        } else {
            source.push_back(call);
            ends.push_back(static_cast<I64>(qudits.size()));
            open = call;
        }
    }
    void add(Added added, I64 qudit, I64 target, I64 row) {
        qudits.push_back(qudit);
        targets.push_back(target);
        ir_rows.push_back(row);
        source.push_back(-1 - static_cast<I64>(added));
        ends.push_back(static_cast<I64>(qudits.size()));
        open = -1;
    }
};

// ends, gates and kinds have one entry per call, qudits and targets one per operation, and params is the
// list of the calls' params.  units maps a Pauli's name to (x, z) and refused has a bit per gate id.
nb::object feedback_rewrite(In ends_, In gates_, In kinds_, In qudits_, In targets_, nb::list params, I64 n,
                            I64 d, I64 feedback_gate, std::uint64_t refused, nb::dict units) {
    const I64 *ends = ends_.data(), *gates = gates_.data(), *kinds = kinds_.data(), *qudits = qudits_.data(),
              *targets = targets_.data();
    const I64 calls = static_cast<I64>(ends_.shape(0)), count = calls ? ends[calls - 1] : 0;
    require(len_of(gates_) == calls, "feedback_rewrite: gates has the wrong length");
    require(len_of(kinds_) == calls, "feedback_rewrite: kinds has the wrong length");
    require(len_of(targets_) == len_of(qudits_), "feedback_rewrite: targets has the wrong length");
    if (static_cast<I64>(params.size()) != calls || count > static_cast<I64>(qudits_.shape(0))) return nb::none();

    std::vector<I64> gate(count), call(count), qudit(qudits, qudits + count), target(targets, targets + count);
    std::vector<I64> feedback_at(count, -1), record_of(count, -1), measured;
    std::vector<Feedback> feedback;
    auto wrap = [n](I64& a) {
        if (a < -n || a >= n) return false;
        if (a < 0) a += n;
        return true;
    };
    for (I64 c = 0, i = 0; c < calls; ++c) {
        const I64 id = gates[c];
        if (id < 0 || (id < 64 && (refused >> id & 1))) return nb::none();
        for (; i < ends[c]; ++i) {
            gate[i] = id;
            call[i] = c;
            if (acts(id)) {
                if (!(kinds[c] & 1) || !wrap(qudit[i])) return nb::none();
                if (two_qudit(id) && (!(kinds[c] & 2) || !wrap(target[i]))) return nb::none();
                if (id == kM || id == kMX) {
                    record_of[i] = static_cast<I64>(measured.size());
                    measured.push_back(i);
                }
            } else if (id == feedback_gate) {
                if (!(kinds[c] & 1) || !wrap(qudit[i])) return nb::none();
                PyObject* values = PyList_GET_ITEM(params.ptr(), c);
                if (!PyDict_CheckExact(values)) return nb::none();
                PyObject* rec = PyDict_GetItemString(values, "rec");
                PyObject* pauli = PyDict_GetItemString(values, "pauli");
                if (!rec || !pauli || !PyLong_CheckExact(rec) || !PyUnicode_CheckExact(pauli)) return nb::none();
                int overflow = 0;
                I64 record = PyLong_AsLongLongAndOverflow(rec, &overflow);
                if (overflow) return nb::none();
                const I64 seen = static_cast<I64>(measured.size());
                if (record < 0) record += seen;
                PyObject* pair = PyDict_GetItem(units.ptr(), pauli);
                if (record < 0 || record >= seen || !pair) return nb::none();
                feedback_at[i] = static_cast<I64>(feedback.size());
                feedback.push_back({record, qudit[i], static_cast<int>(PyLong_AsLong(PyTuple_GET_ITEM(pair, 0))),
                                    static_cast<int>(PyLong_AsLong(PyTuple_GET_ITEM(pair, 1)))});
            }
        }
    }

    const I64 records = static_cast<I64>(measured.size());
    // Per record, the position of the first gate, noise or FEEDBACK after it on the measured qudit.
    std::vector<I64> next_use(records, count), waiting(static_cast<std::size_t>(n), -1);
    auto use = [&](I64 a, I64 i) {
        if (waiting[a] >= 0) {
            next_use[waiting[a]] = i;
            waiting[a] = -1;
        }
    };
    for (I64 i = 0; i < count; ++i) {
        if (feedback_at[i] >= 0) {
            use(feedback[feedback_at[i]].qudit, i);
        } else if (acts(gate[i])) {
            use(qudit[i], i);
            if (two_qudit(gate[i])) use(target[i], i);
            if (record_of[i] >= 0) waiting[qudit[i]] = record_of[i];
        }
    }

    // The runs of FEEDBACK that return a qudit just measured with M to |0>.  in_reset: 2 for the last
    // gate of a run, which becomes the RESET, 1 for the others.
    std::vector<char> in_reset(count, 0);
    for (I64 record = 0; record < records; ++record) {
        const I64 at = measured[record];
        I64 i = next_use[record];
        if (i >= count || feedback_at[i] < 0 || gate[at] != kM) continue;
        const I64 first = i;
        I64 x = 0;
        while (i < count && feedback_at[i] >= 0 && feedback[feedback_at[i]].record == record &&
               feedback[feedback_at[i]].qudit == qudit[at]) {
            x += feedback[feedback_at[i]].x;
            ++i;
        }
        if (i > first && (x + 1) % d == 0) {
            std::fill(in_reset.begin() + first, in_reset.begin() + i, char{1});
            in_reset[i - 1] = 2;
        }
    }

    std::vector<I64> last_reader(records, -1), control(records, -1);
    for (I64 i = 0; i < count; ++i)
        if (feedback_at[i] >= 0 && !in_reset[i]) last_reader[feedback[feedback_at[i]].record] = i;

    Out out;
    out.source.reserve(static_cast<std::size_t>(calls + 2 * feedback.size()));
    std::priority_queue<I64, std::vector<I64>, std::greater<I64>> free;
    std::vector<char> taken;                                    // per spare
    std::vector<I64> release(count, -1), next_release;          // lists of spares, by position and by spare
    I64 spares = 0, row = 0;
    for (I64 i = 0; i < count; ++i) {
        const I64 id = gate[i], c = call[i];
        if (feedback_at[i] >= 0) {
            out.open = -1;
            const Feedback& f = feedback[feedback_at[i]];
            if (in_reset[i] == 2) {
                out.add(AddReset, f.qudit, 0, row);
                out.kept.push_back(0);
            } else if (!in_reset[i]) {
                if (f.x) out.add(f.x < 0 ? AddCnotInv : AddCnot, control[f.record], f.qudit, row);
                if (f.z) out.add(f.z < 0 ? AddCzInv : AddCz, control[f.record], f.qudit, row);
            }
            for (I64 spare = release[i]; spare >= 0; spare = next_release[spare]) free.push(spare);
        } else if (id == kIdentity) {
            out.open = -1;
            continue;                                           // no IR row, and no gate
        } else {
            out.copy(c, qudit[i], target[i], row);
            if (id == kM || id == kMX || id == kReset) {
                out.kept.push_back(1);
                const I64 record = record_of[i];
                if (record >= 0 && last_reader[record] >= 0) {
                    const I64 a = qudit[i];
                    if (id == kM && next_use[record] > last_reader[record]) {
                        control[record] = a;                    // it controls from its own qudit
                    } else {
                        I64 spare;
                        if (!free.empty()) {
                            spare = free.top();
                            free.pop();
                        } else {
                            spare = spares++;
                            taken.push_back(0);
                            next_release.push_back(-1);
                        }
                        if (taken[spare]) {
                            out.add(AddReset, n + spare, 0, row);
                            out.kept.push_back(0);
                        }
                        taken[spare] = 1;
                        control[record] = n + spare;
                        if (id == kMX) out.add(AddHInv, a, 0, row);
                        out.add(AddCnot, a, n + spare, row);
                        if (id == kMX) out.add(AddH, a, 0, row);
                        next_release[spare] = release[last_reader[record]];
                        release[last_reader[record]] = spare;
                    }
                }
            }
        }
        ++row;
    }
    return nb::make_tuple(array_of(std::move(out.source)), array_of(std::move(out.ends)),
                          array_of(std::move(out.qudits)), array_of(std::move(out.targets)),
                          array_of(std::move(out.ir_rows)), array_of(std::move(out.kept)), spares);
}

}  // namespace

void bind_feedback_rewrite(nb::module_& m) {
    m.def("feedback_rewrite", &feedback_rewrite);
}

}  // namespace sdim_native
