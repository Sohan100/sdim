// The base class of sdim/_pauli_string.py's PauliString for one string: the operators that Python's own time would
// dominate.  An object holds nothing until it is first used here (ensure), and arrays of strings are never held, so
// that everything else goes to the methods of the Python class.  Without the extension a Python base stands in.

#include <nanobind/nanobind.h>

#include <algorithm>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

namespace nb = nanobind;

namespace sdim_native {
namespace {

using U64 = std::uint64_t;

// One string: d is x then z, at q = 2 as words of 64 qubits with zeros after the last, else one entry per qudit.
struct Core {
    bool held = false;
    U64 q = 2, phase = 0;
    std::size_t n = 0;
    std::vector<U64> d;
    std::size_t half() const { return d.size() / 2; }
    U64 order() const { return q == 2 ? 4 : q; }
};

std::size_t width(U64 q) { return q == 2 ? 8 : q < 128 ? 1 : q < (1u << 15) ? 2 : 4; }

template <typename T>
void widen(const void* from, U64* to, std::size_t count) {
    const T* at = static_cast<const T*>(from);
    for (std::size_t k = 0; k < count; ++k) to[k] = at[k];
}

template <typename T>
void narrow(const U64* from, char* to, std::size_t count) {
    T* at = reinterpret_cast<T*>(to);
    for (std::size_t k = 0; k < count; ++k) at[k] = static_cast<T>(from[k]);
}

void read_row(nb::handle array, U64 q, U64* to, std::size_t count) {
    Py_buffer view;
    if (PyObject_GetBuffer(array.ptr(), &view, PyBUF_C_CONTIGUOUS) != 0) throw nb::python_error();
    const bool good = static_cast<std::size_t>(view.len) == count * width(q);
    if (good) {
        switch (width(q)) {
            case 1: widen<std::uint8_t>(view.buf, to, count); break;
            case 2: widen<std::uint16_t>(view.buf, to, count); break;
            case 4: widen<std::uint32_t>(view.buf, to, count); break;
            default: widen<U64>(view.buf, to, count);
        }
    }
    PyBuffer_Release(&view);
    if (!good) throw nb::value_error("the rows of a Pauli string have the wrong lengths");
}

nb::bytes row_bytes(U64 q, const U64* from, std::size_t count) {
    std::vector<U64> room((count * width(q) + 7) / 8);
    char* to = reinterpret_cast<char*>(room.data());
    switch (width(q)) {
        case 1: narrow<std::uint8_t>(from, to, count); break;
        case 2: narrow<std::uint16_t>(from, to, count); break;
        case 4: narrow<std::uint32_t>(from, to, count); break;
        default: narrow<U64>(from, to, count);
    }
    return nb::bytes(to, count * width(q));
}

// Holds the string of self, if it is a single one.
Core* ensure(nb::handle self) {
    Core& c = *nb::inst_ptr<Core>(self);
    if (c.held) return &c;
    const nb::object got = self.attr("_for_core")();
    if (got.is_none()) return nullptr;
    const nb::tuple t = nb::borrow<nb::tuple>(got);
    c.q = nb::cast<U64>(t[0]);
    c.n = nb::cast<std::size_t>(t[1]);
    c.phase = nb::cast<U64>(t[2]);
    const std::size_t len = c.q == 2 ? (c.n + 63) / 64 : c.n;
    c.d.resize(2 * len);
    read_row(t[3], c.q, c.d.data(), len);
    read_row(t[4], c.q, c.d.data() + len, len);
    c.held = true;
    return &c;
}

// The two cores if self and other are single strings of one shape, else false.
bool pair(nb::handle self, nb::handle other, Core*& a, Core*& b) {
    if (!nb::isinstance<Core>(other)) return false;
    return (a = ensure(self)) && (b = ensure(other)) && a->q == b->q && a->n == b->n;
}

// The attributes of the Python class that were read from the string.
void forget_attributes(nb::handle self) {
    PyObject* dict = PyObject_GenericGetDict(self.ptr(), nullptr);
    if (!dict) throw nb::python_error();
    PyDict_Clear(dict);
    Py_DECREF(dict);
}

// out = a * b.  out may be a or b.
void product(const Core& a, const Core& b, Core& out) {
    const std::size_t len = a.half();
    const U64 *u = a.d.data(), *v = b.d.data();
    U64* o = out.d.data();
    const U64 q = a.q, before = a.phase + b.phase;
    if (q == 2) {
        U64 carried = 0;
        for (std::size_t k = 0; k < len; ++k) {
            carried ^= u[len + k] & v[k];
            o[k] = u[k] ^ v[k];
            o[len + k] = u[len + k] ^ v[len + k];
        }
        out.phase = (before + 2 * (std::popcount(carried) & 1)) & 3;
        return;
    }
    // Below 2**16 the products are below 2**32 and their sum needs one reduction at the end.
    U64 total = 0;
    if (q < (1u << 16)) {
        for (std::size_t k = 0; k < len; ++k) total += u[len + k] * v[k];
    } else {
        for (std::size_t k = 0; k < len; ++k) total += u[len + k] * v[k] % q;
    }
    for (std::size_t k = 0; k < 2 * len; ++k) {
        const U64 sum = u[k] + v[k];
        o[k] = sum >= q ? sum - q : sum;
    }
    out.phase = (before + total % q) % q;
}

bool commuting(const Core& a, const Core& b) {
    const std::size_t len = a.half();
    const U64 *u = a.d.data(), *v = b.d.data();
    const U64 q = a.q;
    if (q == 2) {
        U64 all = 0;
        for (std::size_t k = 0; k < len; ++k) all ^= (u[len + k] & v[k]) ^ (u[k] & v[len + k]);
        return !(std::popcount(all) & 1);
    }
    U64 one = 0, two = 0;
    if (q < (1u << 16)) {
        for (std::size_t k = 0; k < len; ++k) {
            one += u[len + k] * v[k];
            two += u[k] * v[len + k];
        }
    } else {
        for (std::size_t k = 0; k < len; ++k) {
            one += u[len + k] * v[k] % q;
            two += u[k] * v[len + k] % q;
        }
    }
    return one % q == two % q;
}

nb::object multiply(nb::handle self, nb::handle other) {
    Core *a, *b;
    if (!pair(self, other, a, b)) return self.attr("_mul_python")(other);
    nb::object made = nb::inst_alloc(self.type());
    Core* out = nb::inst_ptr<Core>(made);
    new (out) Core{true, a->q, 0, a->n, std::vector<U64>(a->d.size())};
    nb::inst_mark_ready(made);
    product(*a, *b, *out);
    return made;
}

nb::object multiply_in_place(nb::object self, nb::handle other) {
    Core *a, *b;
    if (!pair(self, other, a, b)) return self.attr("_imul_python")(other);
    product(*a, *b, *a);
    forget_attributes(self);
    return self;
}

// (x, z) of a letter, or at q = 2 of a code, false for anything that the Python method reads.
bool factor(nb::handle value, U64 q, U64& x, U64& z) {
    PyObject* v = value.ptr();
    if (PyUnicode_CheckExact(v) && PyUnicode_GET_LENGTH(v) == 1) {
        switch (PyUnicode_READ_CHAR(v, 0)) {
            case 'I': case '_': x = 0, z = 0; return true;
            case 'X': x = 1, z = 0; return true;
            case 'Y': x = 1, z = 1; return true;
            case 'Z': x = 0, z = 1; return true;
            default: return false;
        }
    }
    if (q == 2 && PyLong_CheckExact(v)) {
        int overflow = 0;
        const long code = PyLong_AsLongAndOverflow(v, &overflow);
        if (overflow || code < 0 || code > 3) return false;
        x = code == 1 || code == 2, z = code >= 2;
        return true;
    }
    return false;
}

void set_item(nb::handle self, nb::handle index, nb::handle value) {
    U64 x, z;
    Core* c = PyLong_CheckExact(index.ptr()) ? ensure(self) : nullptr;
    if (c && factor(value, c->q, x, z)) {
        int overflow = 0;
        long long k = PyLong_AsLongLongAndOverflow(index.ptr(), &overflow);
        const long long n = static_cast<long long>(c->n);
        if (!overflow && k >= -n && k < n) {
            if (k < 0) k += n;
            const std::size_t len = c->half();
            const U64 q = c->q;
            if (q == 2) {
                const U64 bit = U64{1} << (k % 64);
                U64 &wx = c->d[k / 64], &wz = c->d[len + k / 64];
                const U64 before = (wx & wz & bit) != 0;
                wx = x ? wx | bit : wx & ~bit;
                wz = z ? wz | bit : wz & ~bit;
                c->phase = (c->phase + 4 - before + (x & z)) & 3;
            } else {
                // The factor in front of the Weyl operator stays: X^x Z^z = w^(x z / 2) W(x, z).
                const U64 before = c->d[k] * c->d[len + k] % q;
                c->d[k] = x, c->d[len + k] = z;
                c->phase = (c->phase + (x * z + q - before) % q * ((q + 1) / 2)) % q;
            }
            forget_attributes(self);
            return;
        }
    }
    self.attr("_setitem_python")(index, value);
}

// The string of a dense form at q = 2 with no spaces, "-iXY_Z", or None for any other text.
nb::object dense(nb::handle type, nb::str text) {
    Py_ssize_t size = 0;
    const char* s = PyUnicode_AsUTF8AndSize(text.ptr(), &size);
    if (!s) throw nb::python_error();
    Py_ssize_t first = 0;
    U64 phase = 0;
    if (first < size && (s[first] == '+' || s[first] == '-')) phase = s[first++] == '-' ? 2 : 0;
    if (first < size && s[first] == 'i') ++phase, ++first;
    const std::size_t n = static_cast<std::size_t>(size - first), len = (n + 63) / 64;
    std::vector<U64> d(2 * len);
    U64 ys = 0;
    for (std::size_t k = 0; k < n; ++k) {
        U64 x = 0, z = 0;
        switch (s[first + k]) {
            case 'I': case '_': break;
            case 'X': x = 1; break;
            case 'Y': x = 1, z = 1, ++ys; break;
            case 'Z': z = 1; break;
            default: return nb::none();
        }
        d[k / 64] |= x << (k % 64);
        d[len + k / 64] |= z << (k % 64);
    }
    nb::object made = nb::inst_alloc(type);
    new (nb::inst_ptr<Core>(made)) Core{true, 2, (phase + ys) & 3, n, std::move(d)};
    nb::inst_mark_ready(made);
    return made;
}

// The sign of one row of a tableau at q = 2, from its block: bits (2, rows, words) and the rows' phases, uint8
// exponents of i.  Returns 0 to 3, the exponent of i in front of the letters.
int sign_of_row(nb::handle bits, nb::handle phases, Py_ssize_t row) {
    Py_buffer b, p;
    if (PyObject_GetBuffer(bits.ptr(), &b, PyBUF_STRIDES) != 0) throw nb::python_error();
    if (PyObject_GetBuffer(phases.ptr(), &p, PyBUF_STRIDES) != 0) {
        PyBuffer_Release(&b);
        throw nb::python_error();
    }
    const bool good = b.ndim == 3 && b.shape[0] == 2 && b.itemsize == 8 && b.strides[2] == 8 && p.ndim == 1 &&
                      p.itemsize == 1 && p.shape[0] == b.shape[1] && row >= 0 && row < b.shape[1];
    int made = 0;
    if (good) {
        const char* at = static_cast<const char*>(b.buf) + row * b.strides[1];
        const U64 *x = reinterpret_cast<const U64*>(at), *z = reinterpret_cast<const U64*>(at + b.strides[0]);
        U64 ones = 0;
        for (Py_ssize_t k = 0; k < b.shape[2]; ++k) ones += std::popcount(x[k] & z[k]);
        const U64 phase = *(static_cast<const std::uint8_t*>(p.buf) + row * p.strides[0]);
        made = static_cast<int>((phase - ones) & 3);
    }
    PyBuffer_Release(&b);
    PyBuffer_Release(&p);
    if (!good) throw nb::value_error("not a row of a tableau");
    return made;
}

}  // namespace

void bind_pauli_string(nb::module_& m) {
    nb::class_<Core>(m, "PauliCore")
        .def(nb::new_([](nb::args, nb::kwargs) { return Core(); }))
        .def("__mul__", &multiply, nb::is_operator())
        .def("__imul__", &multiply_in_place, nb::is_operator())
        .def("__eq__", [](nb::handle self, nb::handle other) -> nb::object {
            if (!nb::isinstance<Core>(other)) return nb::borrow(Py_NotImplemented);
            Core *a = ensure(self), *b = a ? ensure(other) : nullptr;
            if (!b) return self.attr("_eq_python")(other);
            return nb::bool_(a->q == b->q && a->n == b->n && a->phase == b->phase && a->d == b->d);
        }, nb::is_operator())
        .def("commutes", [](nb::handle self, nb::handle other) -> nb::object {
            Core *a, *b;
            if (!pair(self, other, a, b)) return self.attr("_commutes_python")(other);
            return nb::bool_(commuting(*a, *b));
        }, nb::arg("other"), "Whether the two commute, string by string.")
        .def("__len__", [](nb::handle self) {
            const Core& c = *nb::inst_ptr<Core>(self);
            if (c.held) return c.n;
            const nb::object shape = self.attr("_labels_shape");
            return nb::cast<std::size_t>(shape[nb::len(shape) - 1]);
        })
        .def("__setitem__", &set_item, nb::arg("index"), nb::arg("value").none())
        // (q, n, phase, x, z), x and z as bytes of the words that the Python class holds, or None.
        .def("_state", [](const Core& c) -> nb::object {
            if (!c.held) return nb::none();
            const std::size_t len = c.half();
            return nb::make_tuple(c.q, c.n, c.phase, row_bytes(c.q, c.d.data(), len),
                                  row_bytes(c.q, c.d.data() + len, len));
        })
        .def("_forget", [](Core& c) { c.held = false; c.d = {}; })
        .def_static("_dense", &dense);
    m.def("pauli_sign_of_row", &sign_of_row);
}

}  // namespace sdim_native
