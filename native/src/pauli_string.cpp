// The base class of sdim/_pauli_string.py's PauliString: it holds one string from the first time that one of the
// operators here takes it, and runs those that Python's own time would dominate.  See held.hpp for where a string is.
// Arrays of strings are never held.  Without the extension a Python base stands in.

#include "held.hpp"
#include "utf8_of.hpp"

#include <nanobind/nanobind.h>

#include <algorithm>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

namespace sdim_native {
namespace {

using U64 = std::uint64_t;

// One string: d is x then z, at q = 2 as words of 64 qubits with zeros after the last, else one entry per qudit.  The
// length of d is fixed by q and n.
struct Core {
    U64 q = 2, phase = 0;
    std::size_t n = 0;
    std::shared_ptr<std::vector<U64>> d;      // null until held
    bool holds() const { return static_cast<bool>(d); }
    std::size_t half() const { return d->size() / 2; }
    static std::size_t half_of(U64 q, std::size_t n) { return q == 2 ? (n + 63) / 64 : n; }
};
using Object = Held<Core>;

std::size_t width(U64 q) { return q == 2 ? 8 : q < 128 ? 1 : q < (1u << 15) ? 2 : 4; }

template <typename T>
void narrow(const U64* from, char* to, std::size_t count) {
    T* at = reinterpret_cast<T*>(to);
    for (std::size_t k = 0; k < count; ++k) at[k] = static_cast<T>(from[k]);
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

// The entries of a buffer of unsigned integers, or of int64 that are not negative, with any stride.
struct View {
    Py_buffer view{};
    bool held = false;
    explicit View(nb::handle array) {
        held = PyObject_GetBuffer(array.ptr(), &view, PyBUF_STRIDES) == 0;
        if (!held) PyErr_Clear();
    }
    ~View() {
        if (held) PyBuffer_Release(&view);
    }
    View(const View&) = delete;
    View& operator=(const View&) = delete;
    U64 at(Py_ssize_t k) const {
        const char* from = static_cast<const char*>(view.buf) + (view.ndim ? k * view.strides[0] : 0);
        U64 made = 0;
        std::memcpy(&made, from, view.itemsize < 8 ? view.itemsize : 8);      // little-endian
        return made;
    }
};

// The low bits of the entries into words: as bytes, which compilers do a vector at a time where the entries are
// contiguous, then eight bytes at once, as the product puts bit 0 of byte k at bit 56 + k.
void pack_bits(const View& view, U64* to) {
    const Py_buffer& from = view.view;
    const std::size_t n = static_cast<std::size_t>(from.shape[0]);
    for (std::size_t first = 0; first < n; first += 64) {
        const std::size_t count = n - first < 64 ? n - first : 64;
        std::uint8_t low[64] = {};
        if (from.strides[0] == 8 && from.itemsize == 8) {
            const char* at = static_cast<const char*>(from.buf) + 8 * first;
            for (std::size_t k = 0; k < count; ++k) low[k] = static_cast<std::uint8_t>(at[8 * k] & 1);
        } else {
            for (std::size_t k = 0; k < count; ++k)
                low[k] = static_cast<std::uint8_t>(view.at(first + k) & 1);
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

// The names of the slots, interned once.
enum Slot { kDimension, kPhase, kShape, kInts, kWords };
nb::object get(nb::handle value, Slot slot) {
    static PyObject* const names[] = {
        PyUnicode_InternFromString("dimension"), PyUnicode_InternFromString("phase"),
        PyUnicode_InternFromString("shape"), PyUnicode_InternFromString("ints"),
        PyUnicode_InternFromString("words")};
    PyObject* found = PyObject_GetAttr(value.ptr(), names[slot]);      // a slot, which runs no Python code
    if (!found) throw nb::python_error();
    return nb::steal(found);
}

// The number of qudits of the value of a single string, or -1.
Py_ssize_t length_of(nb::handle value) {
    const nb::object shape = get(value, kShape);
    if (!PyTuple_CheckExact(shape.ptr()) || PyTuple_GET_SIZE(shape.ptr()) != 1) return -1;
    return PyLong_AsSsize_t(PyTuple_GET_ITEM(shape.ptr(), 0));
}

// Holds the string of self, if it is a single one, and says whether it does.  No Python code runs.
bool hold(nb::handle self) {
    Object& object = *nb::inst_ptr<Object>(self);
    if (object.core.d) return true;
    const Dict dict(self);
    const nb::object value = python_value(dict);
    if (!value.is_valid()) return false;
    const Py_ssize_t n = length_of(value);
    if (n < 0) return false;
    Core made;
    made.q = PyLong_AsUnsignedLongLong(get(value, kDimension).ptr());
    made.n = static_cast<std::size_t>(n);
    {
        const nb::object phase = get(value, kPhase);
        const View view(phase);
        if (!view.held) return false;
        made.phase = view.at(0);
    }
    const std::size_t len = Core::half_of(made.q, made.n);
    nb::object parts = get(value, kInts);
    const bool ints = !parts.is_none();
    made.d = std::make_shared<std::vector<U64>>();
    if (!ints) parts = get(value, kWords);
    if (!PyTuple_CheckExact(parts.ptr()) || PyTuple_GET_SIZE(parts.ptr()) != 2) return false;
    std::vector<U64>& d = *made.d;
    d.reserve(2 * len);                             // and no zeros written first where the entries are copied
    for (int part = 0; part < 2; ++part) {
        const View view(PyTuple_GET_ITEM(parts.ptr(), part));
        const std::size_t count = ints ? made.n : len;
        if (!view.held || view.view.ndim != 1 || static_cast<std::size_t>(view.view.shape[0]) != count)
            throw nb::value_error("the rows of a Pauli string have the wrong lengths");
        if (count && view.view.itemsize == 8 && view.view.strides[0] == 8 && (!ints || made.q != 2) &&
            reinterpret_cast<std::uintptr_t>(view.view.buf) % 8 == 0) {
            const U64* from = static_cast<const U64*>(view.view.buf);
            d.insert(d.end(), from, from + count);
            continue;
        }
        d.resize((part + 1) * len);
        U64* to = d.data() + part * len;
        if (ints && made.q == 2) {
            pack_bits(view, to);
        } else {
            for (std::size_t k = 0; k < count; ++k) to[k] = view.at(k);
        }
    }
    object.core = made;
    object.value = value;           // it says what the core says
    if (PyDict_DelItem(dict.object, value_key()) != 0) throw nb::python_error();
    return true;
}

// Snapshots of self and other if both are single strings of one shape, else false.
bool pair(nb::handle self, nb::handle other, Core& a, Core& b) {
    if (!nb::isinstance<Object>(other) || !hold(self) || !hold(other)) return false;
    a = nb::inst_ptr<Object>(self)->core;
    b = nb::inst_ptr<Object>(other)->core;
    return a.d && b.d && a.q == b.q && a.n == b.n;
}

// The value of a held string, made by Python of copies.
nb::object value_of(nb::handle self, const Core& core) {
    const std::size_t len = core.half();
    const nb::bytes x = row_bytes(core.q, core.d->data(), len), z = row_bytes(core.q, core.d->data() + len, len);
    return self.attr("_value_of")(core.q, core.n, core.phase, x, z);
}

nb::object value(nb::handle self) { return read<Core>(self, value_of); }

nb::object multiply(nb::handle self, nb::handle other) {
    if (nb::isinstance<Object>(other)) {
        const nb::object made = blank<Core>(self.type());      // first, as making an object may run Python code
        Core a, b;
        if (pair(self, other, a, b)) {
            Core& out = nb::inst_ptr<Object>(made)->core;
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
    Object& object = *nb::inst_ptr<Object>(self);
    a = Core{};                                 // so that only b may share the memory, where other is self
    writable(object.core.d);
    product(object.core, b, object.core);
    const nb::object old = written(object);
    return self;
}

// Adds k to the phase of a single string, and says whether it is one.
bool add_phase(nb::handle self, U64 k) {
    if (!hold(self)) return false;
    Object& object = *nb::inst_ptr<Object>(self);
    object.core.phase = (object.core.phase + k) % (object.core.q == 2 ? 4 : object.core.q);
    const nb::object old = written(object);
    return true;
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
    if (PyLong_CheckExact(index.ptr()) && hold(self)) {
        Object& object = *nb::inst_ptr<Object>(self);
        Core& c = object.core;
        U64 x, z;
        const long long k = factor(value, c.q, x, z) ? position(index, c.n) : -1;
        if (k >= 0) {
            writable(c.d);
            U64* d = c.d->data();
            const std::size_t len = c.half();
            const U64 q = c.q;
            if (q == 2) {
                const U64 bit = U64{1} << (k % 64);
                U64 &wx = d[k / 64], &wz = d[len + k / 64];
                const U64 before = (wx & wz & bit) != 0;
                wx = x ? wx | bit : wx & ~bit;
                wz = z ? wz | bit : wz & ~bit;
                c.phase = (c.phase + 4 - before + (x & z)) & 3;
            } else {
                // The factor in front of the Weyl operator stays: X^x Z^z = w^(x z / 2) W(x, z).
                const U64 before = d[k] * d[len + k] % q;
                d[k] = x, d[len + k] = z;
                c.phase = (c.phase + (x * z + q - before) % q * ((q + 1) / 2)) % q;
            }
            const nb::object old = written(object);
            return;
        }
    }
    self.attr("_setitem_python")(index, value);
}

// The factor of one qudit, at q = 2 its code 0 to 3, else (x, z), from the held string or from the int64 entries of
// its value.  Python reads the rest.
nb::object get_item(nb::handle self, nb::handle index) {
    const Object& object = *nb::inst_ptr<Object>(self);
    if (PyLong_CheckExact(index.ptr())) {
        U64 x = 0, z = 0, q = 0;
        if (object.core.d) {
            const Core& c = object.core;
            const long long k = position(index, c.n);
            if (k >= 0) {
                const U64* d = c.d->data();
                const std::size_t len = c.half();
                q = c.q;
                x = q == 2 ? (d[k / 64] >> (k % 64)) & 1 : d[k];
                z = q == 2 ? (d[len + k / 64] >> (k % 64)) & 1 : d[len + k];
            }
        } else {
            const Dict dict(self);
            const nb::object value = python_value(dict);
            const Py_ssize_t n = value.is_valid() ? length_of(value) : -1;
            const long long k = n < 0 ? -1 : position(index, static_cast<std::size_t>(n));
            if (k >= 0) {
                const nb::object ints = get(value, kInts);
                if (!ints.is_none()) {
                    const View xs(PyTuple_GET_ITEM(ints.ptr(), 0)), zs(PyTuple_GET_ITEM(ints.ptr(), 1));
                    if (xs.held && zs.held) {
                        x = xs.at(k), z = zs.at(k);
                        q = PyLong_AsUnsignedLongLong(get(value, kDimension).ptr());
                    }
                }
            }
        }
        if (q == 2) return nb::int_(z ? 3 - x : x);
        if (q) return nb::make_tuple(x, z);
    }
    return self.attr("_getitem_python")(index);
}

// The exponent in front of the Weyl operator of a held string, or None.
nb::object weyl(nb::handle self) {
    const Core c = nb::inst_ptr<Object>(self)->core;
    if (!c.d) return nb::none();
    const std::size_t len = c.half();
    const U64 *x = c.d->data(), *z = x + len, q = c.q;
    U64 sum = 0;
    if (q == 2) {
        for (std::size_t k = 0; k < len; ++k) sum += std::popcount(x[k] & z[k]);
        return nb::int_((c.phase + 4 - (sum & 3)) & 3);
    }
    // As in product: below 2**16 one reduction at the end does, and above it the reduced products cannot overflow.
    if (q < (1u << 16)) {
        for (std::size_t k = 0; k < len; ++k) sum += x[k] * z[k];
    } else {
        for (std::size_t k = 0; k < len; ++k) sum += x[k] * z[k] % q;
    }
    return nb::int_((c.phase + q - sum % q * ((q + 1) / 2) % q) % q);
}

[[noreturn]] void refuse(const char* name, const char* way) {
    const std::string text = std::string("a PauliString's ") + name + " cannot be assigned; " + way + ".";
    throw nb::attribute_error(text.c_str());
}

// The string of a dense form at q = 2 with no spaces, "-iXY_Z", or None for any other text.
nb::object dense(nb::handle type, nb::str text) {
    const auto bytes = utf8_of(text.ptr());
    if (!bytes) return nb::none();
    const char* const s = bytes->data();
    const auto size = static_cast<Py_ssize_t>(bytes->size());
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
    nb::object made = blank<Core>(type);
    nb::inst_ptr<Object>(made)->core = Core{2, (phase + ys) & 3, n, std::make_shared<std::vector<U64>>(std::move(d))};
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

const PyType_Slot core_slots[] = {{Py_tp_new, reinterpret_cast<void*>(&core_new<Core>)}, {0, nullptr}};

}  // namespace

void bind_pauli_string(nb::module_& m) {
    nb::class_<Object>(m, "PauliCore", nb::type_slots(core_slots))
        .def("__mul__", &multiply, nb::is_operator())
        .def("__imul__", &multiply_in_place, nb::is_operator())
        .def("__eq__", [](nb::handle self, nb::handle other) -> nb::object {
            if (!nb::isinstance<Object>(other)) return nb::borrow(Py_NotImplemented);
            Core a, b;
            if (!pair(self, other, a, b)) return self.attr("_eq_python")(other);
            return nb::bool_(a.phase == b.phase && *a.d == *b.d);
        }, nb::is_operator())
        .def("commutes", [](nb::handle self, nb::handle other) -> nb::object {
            Core a, b;
            if (!pair(self, other, a, b)) return self.attr("_commutes_python")(other);
            return nb::bool_(commuting(a, b));
        }, nb::arg("other"), "Whether the two commute, string by string.")
        .def("__len__", [](nb::handle self) -> Py_ssize_t {
            const Object& object = *nb::inst_ptr<Object>(self);
            if (object.core.d) return static_cast<Py_ssize_t>(object.core.n);
            const nb::object held = value(self), shape = get(held, kShape);
            return nb::cast<Py_ssize_t>(shape[nb::len(shape) - 1]);
        })
        .def_prop_rw("dimension", [](nb::handle self) -> nb::object {
                         const Object& object = *nb::inst_ptr<Object>(self);
                         if (object.core.d) return nb::int_(object.core.q);
                         return get(value(self), kDimension);
                     },
                     [](nb::handle, nb::handle) { refuse("dimension", "make a new string"); },
                     nb::for_setter(nb::arg("value").none()))
        .def_prop_rw("phase", [](nb::handle self) -> nb::object {
                         const Object& object = *nb::inst_ptr<Object>(self);
                         if (object.core.d && !object.value.is_valid())          // without a value of the whole string
                             return self.attr("_phase_of")(object.core.q, object.core.phase);
                         return get(value(self), kPhase);
                     },
                     [](nb::handle, nb::handle) { refuse("phase", "use p *= -1 or p /= 1j, or p.times_phase(k)"); },
                     nb::for_setter(nb::arg("value").none()))
        .def("__getitem__", &get_item, nb::arg("index").none())
        .def("__setitem__", &set_item, nb::arg("index").none(), nb::arg("value").none())
        .def("_read", &value)
        .def("_put", [](nb::handle self, nb::handle made) { put<Core>(self, made); })
        .def("_replace", [](nb::handle self, nb::handle old, nb::handle made) {
            return replace<Core>(self, old, made);
        })
        .def("_weyl", &weyl)
        .def("_add_phase", &add_phase)
        // Whether the string is here, and so a single one.
        .def("_held", [](nb::handle self) { return nb::inst_ptr<Object>(self)->core.holds(); })
        .def_static("_dense", &dense);
    m.def("pauli_sign_of_row", &sign_of_row);
}

}  // namespace sdim_native
