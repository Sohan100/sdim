// The base class of sdim/_pauli_string.py's PauliString for one string: the operators that Python's own time would
// dominate.  An object holds nothing until it is first used here (ensure), and arrays of strings are never held, so
// that everything else goes to the methods of the Python class.  Without the extension a Python base stands in.

#include <nanobind/nanobind.h>

#include <algorithm>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

namespace nb = nanobind;

namespace sdim_native {
namespace {

using U64 = std::uint64_t;

// One string: d is x then z, at q = 2 as words of 64 qubits with zeros after the last, else one entry per qudit.
//
// Threads: any call into Python, the making of an object included, may let another thread change or drop a held
// string.  So an operator first does all that may run Python code, then takes a Core by value (a snapshot, whose
// data lives as long as the snapshot) for every string it reads, and calls nothing of Python until it has computed.
// The length of d is fixed by q and n when it is made.
struct Core {
    U64 q = 2, phase = 0;
    std::size_t n = 0;
    std::shared_ptr<std::vector<U64>> d;      // null until held
    std::size_t half() const { return d->size() / 2; }
    static std::size_t half_of(U64 q, std::size_t n) { return q == 2 ? (n + 63) / 64 : n; }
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

// The int64 entries of one axis of the string whose __dict__ this is, where it has them: x, z and their length.
// Nothing here runs Python code.
struct Labels {
    Py_buffer x{}, z{};
    int held = 0;
    explicit Labels(PyObject* dict) {
        PyObject* ints = PyDict_GetItemString(dict, "_ints");
        if (!ints || !PyTuple_CheckExact(ints) || PyTuple_GET_SIZE(ints) != 2) return;
        for (Py_buffer* view : {&x, &z}) {
            if (PyObject_GetBuffer(PyTuple_GET_ITEM(ints, held), view, PyBUF_STRIDES) != 0) {
                PyErr_Clear();
                return;
            }
            ++held;
        }
    }
    ~Labels() {
        if (held > 0) PyBuffer_Release(&x);
        if (held > 1) PyBuffer_Release(&z);
    }
    Labels(const Labels&) = delete;
    Labels& operator=(const Labels&) = delete;
    bool single() const { return held == 2 && x.ndim == 1 && z.ndim == 1 && x.itemsize == 8 && z.itemsize == 8 &&
                                 x.shape[0] == z.shape[0]; }
    static U64 at(const Py_buffer& view, Py_ssize_t k) {
        U64 made;
        std::memcpy(&made, static_cast<const char*>(view.buf) + k * view.strides[0], 8);
        return made;
    }
};

// The low bits of the entries into words: as bytes, which compilers do a vector at a time where the entries are
// contiguous, then eight bytes at once, as the product puts bit 0 of byte k at bit 56 + k.
void pack_bits(const Py_buffer& from, U64* to) {
    const std::size_t n = static_cast<std::size_t>(from.shape[0]);
    for (std::size_t first = 0; first < n; first += 64) {
        const std::size_t count = n - first < 64 ? n - first : 64;
        std::uint8_t low[64] = {};
        if (from.strides[0] == 8) {
            const char* at = static_cast<const char*>(from.buf) + 8 * first;
            for (std::size_t k = 0; k < count; ++k) low[k] = static_cast<std::uint8_t>(at[8 * k] & 1);
        } else {
            for (std::size_t k = 0; k < count; ++k)
                low[k] = static_cast<std::uint8_t>(Labels::at(from, first + k) & 1);
        }
        U64 made = 0;
        for (std::size_t byte = 0; byte < 8; ++byte) {
            U64 eight;
            std::memcpy(&eight, low + 8 * byte, 8);
            made |= ((eight * 0x0102040810204080ULL) >> 56) << (8 * byte);
        }
        to[first / 64] = made;
    }
}

struct Dict {
    PyObject* object;
    explicit Dict(nb::handle self) : object(PyObject_GenericGetDict(self.ptr(), nullptr)) {
        if (!object) throw nb::python_error();
    }
    ~Dict() { Py_DECREF(object); }
    Dict(const Dict&) = delete;
    Dict& operator=(const Dict&) = delete;
};

// A single string with int64 entries, taken from them with no Python code, or false.
bool from_labels(nb::handle self, Core& made) {
    const Dict dict(self);
    const Labels labels(dict.object);
    PyObject* dimension = PyDict_GetItemString(dict.object, "dimension");
    PyObject* phase = PyDict_GetItemString(dict.object, "phase");
    if (!labels.single() || !dimension || !PyLong_CheckExact(dimension) || !phase) return false;
    Py_buffer view;
    if (PyObject_GetBuffer(phase, &view, PyBUF_STRIDES) != 0) {
        PyErr_Clear();
        return false;
    }
    const bool good = view.ndim == 0 && view.itemsize == 8;
    if (good) std::memcpy(&made.phase, view.buf, 8);
    PyBuffer_Release(&view);
    if (!good) return false;
    made.q = PyLong_AsUnsignedLongLong(dimension);
    made.n = static_cast<std::size_t>(labels.x.shape[0]);
    const std::size_t len = Core::half_of(made.q, made.n);
    made.d = std::make_shared<std::vector<U64>>();
    std::vector<U64>& d = *made.d;
    if (made.q == 2) {
        d.resize(2 * len);
        pack_bits(labels.x, d.data());
        pack_bits(labels.z, d.data() + len);
    } else {
        d.reserve(2 * len);
        for (const Py_buffer* part : {&labels.x, &labels.z}) {
            if (part->strides[0] == 8 && reinterpret_cast<std::uintptr_t>(part->buf) % 8 == 0) {
                const U64* from = static_cast<const U64*>(part->buf);
                d.insert(d.end(), from, from + len);
            } else {
                for (std::size_t k = 0; k < len; ++k) d.push_back(Labels::at(*part, k));
            }
        }
    }
    return true;
}

// The string of self as it is now, if it is a single one: a snapshot, or one without data for an array.
Core hold(nb::handle self) {
    Core& c = *nb::inst_ptr<Core>(self);
    if (c.d) return c;
    Core direct;
    if (from_labels(self, direct)) return c = direct;
    const nb::object got = self.attr("_for_core")();
    if (got.is_none()) return Core{};
    const nb::tuple t = nb::borrow<nb::tuple>(got);
    Core made;
    made.q = nb::cast<U64>(t[0]);
    made.n = nb::cast<std::size_t>(t[1]);
    made.phase = nb::cast<U64>(t[2]);
    const std::size_t len = Core::half_of(made.q, made.n);
    made.d = std::make_shared<std::vector<U64>>(2 * len);
    read_row(t[3], made.q, made.d->data(), len);
    read_row(t[4], made.q, made.d->data() + len, len);
    // Another thread may have stored one while Python ran.
    if (!c.d) c = made;
    return c;
}

// Snapshots of self and other if both are single strings of one shape, else false.
bool pair(nb::handle self, nb::handle other, Core& a, Core& b) {
    if (!nb::isinstance<Core>(other)) return false;
    // Both are held first, which may run Python code, and then read with none in between.
    if (!hold(self).d || !hold(other).d) return false;
    a = *nb::inst_ptr<Core>(self);
    b = *nb::inst_ptr<Core>(other);
    return a.d && b.d && a.q == b.q && a.n == b.n;
}

// The attributes of the Python class that were read from the string.  A subclass's own stay.
void forget_attributes(nb::handle self) {
    PyObject* dict = PyObject_GenericGetDict(self.ptr(), nullptr);
    if (!dict) throw nb::python_error();
    for (const char* name : {"dimension", "phase", "_ints", "_words", "_labels_shape", "_letters"})
        if (PyDict_DelItemString(dict, name) != 0) PyErr_Clear();
    Py_DECREF(dict);
}

// out = a * b.  out may be a or b.
void product(const Core& a, const Core& b, Core& out) {
    const std::size_t len = a.half();
    const U64 *u = a.d->data(), *v = b.d->data();
    U64* o = out.d->data();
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
    const U64 *u = a.d->data(), *v = b.d->data();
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

// A new held string of type, to be filled.  Made before any snapshot, as making an object may run Python code.
nb::object blank(nb::handle type) {
    nb::object made = nb::inst_alloc(type);
    new (nb::inst_ptr<Core>(made)) Core{};
    nb::inst_mark_ready(made);
    return made;
}

nb::object multiply(nb::handle self, nb::handle other) {
    if (nb::isinstance<Core>(other)) {
        const nb::object made = blank(self.type());
        Core a, b;
        if (pair(self, other, a, b)) {
            Core& out = *nb::inst_ptr<Core>(made);
            out = Core{a.q, 0, a.n, std::make_shared<std::vector<U64>>(a.d->size())};
            product(a, b, out);
            return made;
        }
    }
    return self.attr("_mul_python")(other);
}

nb::object multiply_in_place(nb::object self, nb::handle other) {
    Core a, b;
    if (!pair(self, other, a, b)) return self.attr("_imul_python")(other);
    product(a, b, a);                                   // in the data of self
    nb::inst_ptr<Core>(self)->phase = a.phase;
    forget_attributes(self);
    return self;
}

// (x, z) of a letter, a label (x, z) of two ints, or at q = 2 a code, false for anything that the Python method reads.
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
    if (PyTuple_CheckExact(v) && PyTuple_GET_SIZE(v) == 2) {
        U64* parts[2] = {&x, &z};
        for (int k = 0; k < 2; ++k) {
            PyObject* one = PyTuple_GET_ITEM(v, k);
            if (!PyLong_CheckExact(one)) return false;
            int overflow = 0;
            long long given = PyLong_AsLongLongAndOverflow(one, &overflow);
            if (overflow) return false;
            const long long m = static_cast<long long>(q);
            *parts[k] = static_cast<U64>((given % m + m) % m);
        }
        return true;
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

// k in [0, n), or -1 for an int that is not a qudit.
long long position(nb::handle index, std::size_t n) {
    int overflow = 0;
    long long k = PyLong_AsLongLongAndOverflow(index.ptr(), &overflow);
    const long long count = static_cast<long long>(n);
    if (overflow || k < -count || k >= count) return -1;
    return k < 0 ? k + count : k;
}

void set_item(nb::handle self, nb::handle index, nb::handle value) {
    if (PyLong_CheckExact(index.ptr()) && hold(self).d) {
        Core& real = *nb::inst_ptr<Core>(self);
        const Core c = real;                            // no Python code from here on
        U64 x, z;
        const long long k = c.d && factor(value, c.q, x, z) ? position(index, c.n) : -1;
        if (k >= 0) {
            U64* d = c.d->data();
            const std::size_t len = c.half();
            const U64 q = c.q;
            if (q == 2) {
                const U64 bit = U64{1} << (k % 64);
                U64 &wx = d[k / 64], &wz = d[len + k / 64];
                const U64 before = (wx & wz & bit) != 0;
                wx = x ? wx | bit : wx & ~bit;
                wz = z ? wz | bit : wz & ~bit;
                real.phase = (c.phase + 4 - before + (x & z)) & 3;
            } else {
                // The factor in front of the Weyl operator stays: X^x Z^z = w^(x z / 2) W(x, z).
                const U64 before = d[k] * d[len + k] % q;
                d[k] = x, d[len + k] = z;
                real.phase = (c.phase + (x * z + q - before) % q * ((q + 1) / 2)) % q;
            }
            forget_attributes(self);
            return;
        }
    }
    self.attr("_setitem_python")(index, value);
}

// The factor of one qudit, at q = 2 its code 0 to 3, else (x, z), from the held string or from its int64 entries.
// Python reads the rest.
nb::object get_item(nb::handle self, nb::handle index) {
    const Core c = *nb::inst_ptr<Core>(self);
    if (c.d && PyLong_CheckExact(index.ptr())) {
        const long long k = position(index, c.n);
        if (k >= 0) {
            const U64* d = c.d->data();
            const std::size_t len = c.half();
            if (c.q != 2) return nb::make_tuple(d[k], d[len + k]);
            const U64 x = (d[k / 64] >> (k % 64)) & 1, z = (d[len + k / 64] >> (k % 64)) & 1;
            return nb::int_(z ? 3 - x : x);
        }
    }
    if (!c.d && PyLong_CheckExact(index.ptr())) {
        U64 x = 0, z = 0, q = 0;
        {
            const Dict dict(self);
            const Labels labels(dict.object);
            PyObject* dimension = PyDict_GetItemString(dict.object, "dimension");
            if (labels.single() && dimension && PyLong_CheckExact(dimension)) {
                const long long k = position(index, static_cast<std::size_t>(labels.x.shape[0]));
                if (k >= 0) {
                    q = PyLong_AsUnsignedLongLong(dimension);
                    x = Labels::at(labels.x, k);
                    z = Labels::at(labels.z, k);
                }
            }
        }
        if (q == 2) return nb::int_(z ? 3 - x : x);
        if (q) return nb::make_tuple(x, z);
    }
    return self.attr("_getitem_python")(index);
}

// The attribute that Python's class holds in its __dict__, made from the held string if it is not there.
nb::object attribute(nb::handle self, const char* name) {
    PyObject* dict = PyObject_GenericGetDict(self.ptr(), nullptr);
    if (!dict) throw nb::python_error();
    PyObject* found = PyDict_GetItemString(dict, name);
    nb::object made = nb::borrow(found);
    if (!found) {
        self.attr("_fill")();
        made = nb::borrow(PyDict_GetItemString(dict, name));
    }
    Py_DECREF(dict);
    if (!made.is_valid()) throw nb::attribute_error("the PauliString changed while it was being read");
    return made;
}

[[noreturn]] void refuse(const char* name, const char* way) {
    const std::string text = std::string("a PauliString's ") + name + " cannot be assigned; " + way + ".";
    throw nb::attribute_error(text.c_str());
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
    nb::object made = blank(type);
    *nb::inst_ptr<Core>(made) = Core{2, (phase + ys) & 3, n, std::make_shared<std::vector<U64>>(std::move(d))};
    return made;
}

// Aligned uint64 and uint8 of this machine's byte order.
bool is_words(const Py_buffer& view) {
    const char* f = view.format;
    if (*f == '@' || *f == '=') ++f;
    return view.itemsize == 8 && (*f == 'L' || *f == 'Q') && !f[1] &&
           reinterpret_cast<std::uintptr_t>(view.buf) % 8 == 0;
}

bool is_bytes(const Py_buffer& view) { return view.itemsize == 1 && view.format[0] == 'B' && !view.format[1]; }

// The sign of one row of a tableau at q = 2, from its block: bits (2, rows, words) and the rows' phases, uint8
// exponents of i.  Returns 0 to 3, the exponent of i in front of the letters.
int sign_of_row(nb::handle bits, nb::handle phases, Py_ssize_t row) {
    Py_buffer b, p;
    if (PyObject_GetBuffer(bits.ptr(), &b, PyBUF_RECORDS_RO) != 0) throw nb::python_error();
    if (PyObject_GetBuffer(phases.ptr(), &p, PyBUF_RECORDS_RO) != 0) {
        PyBuffer_Release(&b);
        throw nb::python_error();
    }
    const bool good = b.ndim == 3 && is_words(b) && b.shape[0] == 2 && b.strides[2] == 8 && b.strides[1] % 8 == 0 &&
                      b.strides[0] % 8 == 0 && p.ndim == 1 && is_bytes(p) && p.shape[0] == b.shape[1] && row >= 0 &&
                      row < b.shape[1];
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

// An empty string of type, whatever the arguments, which are those of the Python class's __init__.
PyObject* core_new(PyTypeObject* type, PyObject*, PyObject*) {
    try {
        return blank(reinterpret_cast<PyObject*>(type)).release().ptr();
    } catch (const std::exception& error) {
        PyErr_SetString(PyExc_MemoryError, error.what());
        return nullptr;
    }
}

const PyType_Slot core_slots[] = {{Py_tp_new, reinterpret_cast<void*>(&core_new)}, {0, nullptr}};

}  // namespace

void bind_pauli_string(nb::module_& m) {
    nb::class_<Core>(m, "PauliCore", nb::type_slots(core_slots))
        .def("__mul__", &multiply, nb::is_operator())
        .def("__imul__", &multiply_in_place, nb::is_operator())
        .def("__eq__", [](nb::handle self, nb::handle other) -> nb::object {
            if (!nb::isinstance<Core>(other)) return nb::borrow(Py_NotImplemented);
            Core a, b;
            if (!pair(self, other, a, b)) return self.attr("_eq_python")(other);
            return nb::bool_(a.phase == b.phase && *a.d == *b.d);
        }, nb::is_operator())
        .def("commutes", [](nb::handle self, nb::handle other) -> nb::object {
            Core a, b;
            if (!pair(self, other, a, b)) return self.attr("_commutes_python")(other);
            return nb::bool_(commuting(a, b));
        }, nb::arg("other"), "Whether the two commute, string by string.")
        .def("__len__", [](nb::handle self) {
            const Core& c = *nb::inst_ptr<Core>(self);
            if (c.d) return c.n;
            const nb::object shape = self.attr("_labels_shape");
            return nb::cast<std::size_t>(shape[nb::len(shape) - 1]);
        })
        .def_prop_rw("dimension", [](nb::handle self) { return attribute(self, "dimension"); },
                     [](nb::handle, nb::handle) { refuse("dimension", "make a new string"); },
                     nb::for_setter(nb::arg("value").none()))
        .def_prop_rw("phase", [](nb::handle self) { return attribute(self, "phase"); },
                     [](nb::handle, nb::handle) { refuse("phase", "use p *= -1 or p /= 1j, or p.times_phase(k)"); },
                     nb::for_setter(nb::arg("value").none()))
        .def("__getitem__", &get_item, nb::arg("index").none())
        .def("__setitem__", &set_item, nb::arg("index").none(), nb::arg("value").none())
        // (q, n, phase, x, z), x and z as bytes of the words that the Python class holds, or None.
        .def("_state", [](nb::handle self) -> nb::object {
            const Core c = *nb::inst_ptr<Core>(self);
            if (!c.d) return nb::none();
            const std::size_t len = c.half();
            return nb::make_tuple(c.q, c.n, c.phase, row_bytes(c.q, c.d->data(), len),
                                  row_bytes(c.q, c.d->data() + len, len));
        })
        .def("_forget", [](Core& c) { c.d.reset(); })
        .def_static("_dense", &dense);
    m.def("pauli_sign_of_row", &sign_of_row);
}

}  // namespace sdim_native
