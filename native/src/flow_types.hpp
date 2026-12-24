// What flows.cpp and time_reverse.cpp share: Paulis at a gate, and the flows that Python gives. Private.
#pragma once

#include "circuit_core.hpp"
#include "slot_objects.hpp"

#include <nanobind/nanobind.h>

#include <algorithm>
#include <cstdint>
#include <vector>

namespace sdim_native {
namespace flow_types {

namespace nb = nanobind;

using I32 = std::int32_t;
using I64 = std::int64_t;
using U32 = std::uint32_t;
using U64 = std::uint64_t;

// The powers of W(x, z) on a qudit.
struct Powers {
    U32 x = 0, z = 0;
    explicit operator bool() const { return x || z; }
    bool operator==(const Powers&) const = default;
};

// U^dag W U = w^e W' for the Clifford gates U, as sdim._flows has them.
class Gates {
public:
    explicit Gates(I64 q) : q_(static_cast<U64>(q)), half_((q_ + 1) / 2) {}

    U32 add(U32 a, U32 b) const {
        const U64 sum = U64{a} + b;
        return static_cast<U32>(sum >= q_ ? sum - q_ : sum);
    }
    U32 negative(U32 a) const { return a ? static_cast<U32>(q_ - a) : 0; }
    U32 subtract(U32 a, U32 b) const { return add(a, negative(b)); }
    U32 times(U64 a, U64 b) const { return static_cast<U32>(a * b % q_); }
    U32 half() const { return static_cast<U32>(half_); }
    U64 q() const { return q_; }
    U32 inverse(U32 a) const {
        I64 r0 = static_cast<I64>(q_), r1 = a, x0 = 0, x1 = 1;
        while (r1) {
            const I64 k = r0 / r1, r = r0 - k * r1, x = x0 - k * x1;
            r0 = r1, r1 = r, x0 = x1, x1 = x;
        }
        return static_cast<U32>(x0 < 0 ? x0 + static_cast<I64>(q_) : x0);
    }

    // Gates 1 to 8 and MUL. Gives e.
    U32 one(const CoreKind& kind, Powers& p) const {
        const U32 x = p.x, z = p.z;
        const bool two = q_ == 2;
        switch (kind.gate) {
            case 1: return z;
            case 2: return negative(z);
            case 3: return negative(x);
            case 4: return x;
            case 5: p = {z, negative(x)}; return two ? x & z : 0;
            case 6: p = {negative(z), x}; return two ? x & z : 0;
            case 7:
                p.z = subtract(z, x);
                return two ? x & (z ^ 1) : times(x, half_);
            case 8:
                p.z = add(z, x);
                return two ? x & z : negative(times(x, half_));
            default:
                p = {times(x, kind.inverse), times(z, kind.factor)};
                return 0;
        }
    }

    // CNOT, CNOT_INV, CZ and CZ_INV with a the control. Gives e.
    U32 two(I32 gate, Powers& a, Powers& b) const {
        U32 e = 0;
        if (gate == 9 || gate == 10) {
            if (q_ == 2) e = a.x & b.z & (b.x ^ a.z ^ 1);
            b.x = gate == 9 ? subtract(b.x, a.x) : add(b.x, a.x);
            a.z = gate == 9 ? add(a.z, b.z) : subtract(a.z, b.z);
        } else {
            if (q_ == 2) e = a.x & b.x & (a.z ^ b.z);
            a.z = gate == 11 ? subtract(a.z, b.x) : add(a.z, b.x);
            b.z = gate == 11 ? subtract(b.z, a.x) : add(b.z, a.x);
        }
        return e;
    }

private:
    U64 q_, half_;
};

struct Factor {
    U32 flow;
    I32 qudit;
    Powers powers;
};

struct Term {
    I64 record;
    U32 flow, value;
};

struct Given {
    std::vector<Factor> input, output;
    std::vector<Term> terms;            // by rising record and flow, each once and not 0
    std::vector<U32> start, end;        // the phases of the outputs and of the inputs
};

inline bool read_int(PyObject* object, I64& out) {
    if (!PyLong_CheckExact(object)) return false;
    int overflow = 0;
    out = PyLong_AsLongLongAndOverflow(object, &overflow);
    return !overflow;
}

inline nb::object field(nb::handle object, PyObject* name) {
    PyObject* found = PyObject_GetAttr(object.ptr(), name);
    if (!found && PyErr_ExceptionMatches(PyExc_AttributeError)) {
        PyErr_Clear();
        return nb::object();
    }
    return made(found);
}

// The names of the fields that FlowReader reads. They are made once and stay.
struct Names {
    PyObject *input, *output, *records, *dimension, *phase, *factors;

    static const Names& get() {
        static const Names names = [] {
            const auto name = [](const char* text) { return made(PyUnicode_InternFromString(text)).release().ptr(); };
            return Names{name("input"), name("output"), name("records"), name("dimension"), name("phase"), name("factors")};
        }();
        return names;
    }
};

// Reads flows. False for one that sdim._flows refuses or that holds something else than ints in their ranges.
class FlowReader {
public:
    FlowReader(I64 qudits, I64 q, I64 records) : n_(qudits), q_(q), records_(records) {}

    bool read(nb::list flows, Given& out) {
        const size_t count = flows.size();
        if (count >= (size_t{1} << 31)) return false;
        for (size_t f = 0; f < count; ++f) {
            const nb::object flow = nb::borrow(flows[f]);
            const auto number = static_cast<U32>(f);
            if (!pauli(field(flow, names_.input), number, out.input, out.end) || !pauli(field(flow, names_.output), number, out.output, out.start))
                return false;
            const nb::object terms = field(flow, names_.records);
            if (!terms.is_valid() || !PyDict_CheckExact(terms.ptr())) return false;
            PyObject *key = nullptr, *value = nullptr;
            Py_ssize_t at = 0;
            while (PyDict_Next(terms.ptr(), &at, &key, &value)) {
                I64 record = 0, power = 0;
                if (!read_int(key, record) || !read_int(value, power) || record < -records_ || record >= records_) return false;
                power %= q_;
                out.terms.push_back({record < 0 ? record + records_ : record, number, static_cast<U32>(power < 0 ? power + q_ : power)});
            }
        }
        const auto before = [](const Term& a, const Term& b) { return a.record != b.record ? a.record < b.record : a.flow < b.flow; };
        std::sort(out.terms.begin(), out.terms.end(), before);
        // One record can be named twice, from the start and from the end.
        size_t kept = 0;
        for (size_t i = 0; i < out.terms.size();) {
            Term sum = out.terms[i];
            U64 value = 0;
            for (; i < out.terms.size() && out.terms[i].record == sum.record && out.terms[i].flow == sum.flow; ++i) value += out.terms[i].value;
            sum.value = static_cast<U32>(value % static_cast<U64>(q_));
            if (sum.value) out.terms[kept++] = sum;
        }
        out.terms.resize(kept);
        return true;
    }

private:
    bool pauli(const nb::object& object, U32 flow, std::vector<Factor>& out, std::vector<U32>& phases) const {
        if (!object.is_valid()) return false;
        const nb::object dimension = field(object, names_.dimension), phase = field(object, names_.phase), factors = field(object, names_.factors);
        I64 value = 0;
        if (!dimension.is_valid() || !read_int(dimension.ptr(), value) || value != q_) return false;
        if (!phase.is_valid() || !read_int(phase.ptr(), value) || value < 0 || value >= q_) return false;
        phases.push_back(static_cast<U32>(value));
        if (!factors.is_valid() || !PyDict_CheckExact(factors.ptr())) return false;
        PyObject *key = nullptr, *pair = nullptr;
        Py_ssize_t at = 0;
        while (PyDict_Next(factors.ptr(), &at, &key, &pair)) {
            I64 qudit = 0, x = 0, z = 0;
            if (!read_int(key, qudit) || qudit < 0 || qudit >= n_ || !PyTuple_CheckExact(pair) || PyTuple_GET_SIZE(pair) != 2 ||
                !read_int(PyTuple_GET_ITEM(pair, 0), x) || !read_int(PyTuple_GET_ITEM(pair, 1), z) || x < 0 || x >= q_ || z < 0 ||
                z >= q_ || (!x && !z))
                return false;
            out.push_back({flow, static_cast<I32>(qudit), {static_cast<U32>(x), static_cast<U32>(z)}});
        }
        return true;
    }

    I64 n_, q_, records_;
    const Names& names_ = Names::get();
};

}  // namespace flow_types
}  // namespace sdim_native
