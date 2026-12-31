// Products of strings of one-qudit Cliffords, the native twin of the kernels of sdim/_clifford_string.py, which
// has the formulas.  An operation is a matrix [[a, b], [c, d]] of SL(2, Z_q) and two phases r, s.  `first` is
// the left factor of the operator product and `second` acts before it.

#include "u128.hpp"

#include "held.hpp"

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <vector>

namespace nb = nanobind;

namespace sdim_native {
namespace {

using U8 = std::uint8_t;
using U64 = std::uint64_t;
using I64 = std::int64_t;
template <class T>
using Planes = nb::ndarray<const T, nb::shape<6, -1>, nb::c_contig, nb::device::cpu, as_given>;
template <class T>
using PlanesOut = nb::ndarray<T, nb::shape<6, -1>, nb::c_contig, nb::device::cpu, as_given>;
using Codes = nb::ndarray<const U8, nb::ndim<1>, nb::c_contig, nb::device::cpu, as_given>;
using CodesOut = nb::ndarray<U8, nb::ndim<1>, nb::c_contig, nb::device::cpu, as_given>;

void need(bool good) {
    if (!good) throw nb::value_error("the arrays of a Clifford string have the wrong sizes");
}

// NumPy arrays may be misaligned, which the loops over words must not be given.
bool aligned(const void* at) { return reinterpret_cast<std::uintptr_t>(at) % 8 == 0; }

// q = 2: a bit of each of the six per qubit, 64 qubits to a word.  out may be f or g.
void qubit_products(const U64* f, const U64* g, U64* out, std::size_t words) {
    for (std::size_t k = 0; k < words; ++k) {
        const U64 a = f[k], b = f[words + k], c = f[2 * words + k], d = f[3 * words + k];
        const U64 r = f[4 * words + k], s = f[5 * words + k];
        const U64 e = g[k], h = g[words + k], i = g[2 * words + k], j = g[3 * words + k];
        const U64 y = (b | c) & ~(a ^ d);
        out[k] = (a & e) ^ (b & i);
        out[words + k] = (a & h) ^ (b & j);
        out[2 * words + k] = (c & e) ^ (d & i);
        out[3 * words + k] = (c & h) ^ (d & j);
        out[4 * words + k] = g[4 * words + k] ^ (r & e) ^ (s & i) ^ (y & e & i);
        out[5 * words + k] = g[5 * words + k] ^ (r & h) ^ (s & j) ^ (y & h & j);
    }
}

void then_qubits(Planes<U64> first_, Planes<U64> second_, PlanesOut<U64> out_) {
    const std::size_t words = first_.shape(1);
    need(second_.shape(1) == words && out_.shape(1) == words && aligned(first_.data()) && aligned(second_.data()) &&
         aligned(out_.data()));
    qubit_products(first_.data(), second_.data(), out_.data(), words);
}

// A code per qudit and the table of all products, for a group of at most 256.
void then_codes(Codes first_, Codes second_, Codes table_, CodesOut out_) {
    const std::size_t n = first_.shape(0);
    std::size_t count = 1;
    while (count * count < table_.shape(0)) ++count;
    need(second_.shape(0) == n && out_.shape(0) == n && count * count == table_.shape(0) && count <= 256);
    const U8 *first = first_.data(), *second = second_.data(), *table = table_.data();
    U8* out = out_.data();
    bool bad = false;
    for (std::size_t k = 0; k < n; ++k) {
        const std::size_t a = first[k], b = second[k];
        bad |= a >= count || b >= count;
        out[k] = bad ? U8{0} : table[a * count + b];
    }
    need(!bad);
}

// Any prime q below 2^31, entries in [0, q).  Every sum stays below 2^63.
void mod_products(const I64* f, const I64* g, I64* out, std::size_t n, U64 q) {
    const U64 inverse = ~U64{0} / q;
    // Barrett's reduction: the quotient found is the true one or one less.
    const auto reduce = [q, inverse](U64 x) {
        const U64 rest = x - static_cast<U64>((static_cast<U128>(x) * U128{inverse}) >> 64) * q;
        return static_cast<I64>(rest >= q ? rest - q : rest);
    };
    for (std::size_t k = 0; k < n; ++k) {
        const U64 a = f[k], b = f[n + k], c = f[2 * n + k], d = f[3 * n + k], r = f[4 * n + k], s = f[5 * n + k];
        const U64 e = g[k], h = g[n + k], i = g[2 * n + k], j = g[3 * n + k], t = g[4 * n + k], u = g[5 * n + k];
        out[k] = reduce(a * e + b * i);
        out[n + k] = reduce(a * h + b * j);
        out[2 * n + k] = reduce(c * e + d * i);
        out[3 * n + k] = reduce(c * h + d * j);
        out[4 * n + k] = reduce(r * e + s * i + t);
        out[5 * n + k] = reduce(r * h + s * j + u);
    }
}

void then_mod(Planes<I64> first_, Planes<I64> second_, U64 q, PlanesOut<I64> out_) {
    const std::size_t n = first_.shape(1);
    need(second_.shape(1) == n && out_.shape(1) == n && q >= 2 && q < (U64{1} << 31) && aligned(first_.data()) &&
         aligned(second_.data()) && aligned(out_.data()));
    mod_products(first_.data(), second_.data(), out_.data(), n, q);
}

// The base class of CliffordString: it holds the data of a string, in the form of sdim/_clifford_string.py, from the
// first time that one of the operators here takes it.  NumPy sees the same memory, so that what Python writes is
// written here.  A new value of a string has new memory, as arrays that were read stay what they were.

struct Tables {      // q = 3: all products and inverses of the 216 codes, given by Python
    std::vector<U8> products, inverses;
    U8 identity = 0;
} tables;

struct Clifford {
    U64 q = 2;
    std::size_t n = 0;
    std::shared_ptr<std::vector<U64>> data;   // null until held; q = 3 has its bytes in the words
    bool holds() const { return static_cast<bool>(data); }
    std::size_t words() const { return (n + 63) / 64; }
    std::size_t item() const { return q == 3 ? 1 : 8; }
    std::size_t bytes() const { return q == 2 ? 48 * words() : q == 3 ? n : 48 * n; }
    U8* codes() const { return reinterpret_cast<U8*>(data->data()); }
    void allocate() { data = std::make_shared<std::vector<U64>>((bytes() + 7) / 8); }
};

// Whether all are codes of q = 3, in a loop of its own, which compilers do a vector at a time.
bool all_codes(const U8* codes, std::size_t n) {
    U8 largest = 0;
    for (std::size_t k = 0; k < n; ++k) largest = codes[k] > largest ? codes[k] : largest;
    return largest < 216;
}

using Object = Held<Clifford>;

// The memory of core as the array of the value (q, n, data), which is read-only.  Writers copy the memory while this
// array or a part of it is alive.
nb::object value_of(nb::handle, const Clifford& c) {
    auto* keep = new std::shared_ptr<std::vector<U64>>(c.data);
    const nb::capsule owner(keep, [](void* p) noexcept { delete static_cast<std::shared_ptr<std::vector<U64>>*>(p); });
    const void* at = c.data->data();
    using Read = nb::ndarray<nb::numpy, nb::ro>;
    const std::size_t width = c.q == 2 ? c.words() : c.n;
    const nb::object made =
        c.q == 3 ? Read(at, {c.n}, owner, {}, nb::dtype<U8>()).cast()
                 : Read(at, {6, width}, owner, {}, c.q == 2 ? nb::dtype<U64>() : nb::dtype<I64>()).cast();
    return nb::make_tuple(c.q, c.n, made);
}

nb::object value(nb::handle self) { return read<Clifford>(self, value_of); }

// Lets go of the array made of the held string, so that a write need not copy the memory.  This can run Python code,
// so it comes first, before the string is looked at.
void release(nb::handle self) { const nb::object old = std::move(nb::inst_ptr<Held<Clifford>>(self)->value); }

// Holds the string of self.  No Python code runs.
void hold(nb::handle self) {
    Object& object = *nb::inst_ptr<Object>(self);
    if (object.core.data) return;
    const Dict dict(self);
    const nb::object found = python_value(dict);
    if (!found.is_valid()) throw nb::attribute_error("this CliffordString was not made.");
    need(PyTuple_CheckExact(found.ptr()) && PyTuple_GET_SIZE(found.ptr()) == 3);
    Clifford made;
    made.q = PyLong_AsUnsignedLongLong(PyTuple_GET_ITEM(found.ptr(), 0));
    made.n = PyLong_AsSize_t(PyTuple_GET_ITEM(found.ptr(), 1));
    made.allocate();
    Py_buffer view;
    if (PyObject_GetBuffer(PyTuple_GET_ITEM(found.ptr(), 2), &view, PyBUF_FULL_RO) != 0) throw nb::python_error();
    bool good = static_cast<std::size_t>(view.len) == made.bytes() &&
                static_cast<std::size_t>(view.itemsize) == made.item();
    if (good && view.len) good = PyBuffer_ToContiguous(made.data->data(), &view, view.len, 'C') == 0;
    PyBuffer_Release(&view);
    need(good);
    object.core = made;
    object.value = found;           // it says what the core says
    if (PyDict_DelItem(dict.object, value_key()) != 0) throw nb::python_error();
}

// A snapshot of self.
Clifford snapshot(nb::handle self) {
    hold(self);
    return nb::inst_ptr<Object>(self)->core;
}

// A string of the shape of like, with memory of its own.
Clifford empty_like(const Clifford& like) {
    Clifford made{like.q, like.n, {}};
    made.allocate();
    return made;
}

// The operator product f * g into out, which may share memory with them.
void compose(const Clifford& f, const Clifford& g, Clifford& out) {
    if (f.q == 2) {
        qubit_products(f.data->data(), g.data->data(), out.data->data(), f.words());
    } else if (f.q == 3) {
        need(tables.products.size() == 216 * 216);
        const U8 *a = f.codes(), *b = g.codes();
        U8* to = out.codes();
        // In locals, or the bytes written would make the compiler read them again each time.
        const U8* table = tables.products.data();
        const std::size_t n = f.n;
        need(all_codes(a, n) && all_codes(b, n));
        for (std::size_t k = 0; k < n; ++k) to[k] = table[a[k] * std::size_t{216} + b[k]];
    } else {
        mod_products(reinterpret_cast<const I64*>(f.data->data()), reinterpret_cast<const I64*>(g.data->data()),
                     reinterpret_cast<I64*>(out.data->data()), f.n, f.q);
    }
}

// Snapshots of self and other if they are strings of one shape, else false.
bool both(nb::handle self, nb::handle other, Clifford& a, Clifford& b) {
    if (!nb::isinstance<Object>(other)) return false;
    a = snapshot(self);
    b = snapshot(other);
    return a.data && b.data && a.q == b.q && a.n == b.n;
}

nb::object product_of(nb::handle self, nb::handle other) {
    if (nb::isinstance<Object>(other)) {
        const nb::object made = blank<Clifford>(self.type());   // first, as making an object may run Python code
        Clifford a, b;
        if (both(self, other, a, b)) {
            Clifford& out = nb::inst_ptr<Object>(made)->core;
            out = empty_like(a);
            compose(a, b, out);
            return made;
        }
    }
    return self.attr("_mul_python")(other);
}

// self ** exponent at q = 2 and 3, where the order of every operation divides 12 and 72.
nb::object power(nb::handle self, nb::handle exponent) {
    const std::uint64_t q = snapshot(self).q;
    if (q > 3 || !PyLong_CheckExact(exponent.ptr())) return self.attr("_pow_python")(exponent);
    int overflow = 0;
    long long e = PyLong_AsLongLongAndOverflow(exponent.ptr(), &overflow);
    if (overflow) return self.attr("_pow_python")(exponent);
    const long long order = q == 2 ? 12 : 72;
    e %= order;
    if (e < 0) e += order;
    const nb::object made = blank<Clifford>(self.type());
    const Clifford c = snapshot(self);
    need(c.data && c.q == q);
    Clifford& out = nb::inst_ptr<Object>(made)->core;
    out = empty_like(c);
    Clifford base = empty_like(c);
    if (c.bytes()) std::memcpy(base.data->data(), c.data->data(), c.bytes());
    // The identity: the bits of a and d, or at q = 3 its code.
    if (c.q == 2) {
        for (std::size_t k = 0; k < c.words(); ++k) {
            const U64 all = k + 1 < c.words() || c.n % 64 == 0 ? ~U64{0} : (U64{1} << (c.n % 64)) - 1;
            out.data->data()[k] = out.data->data()[3 * c.words() + k] = all;
        }
    } else if (c.n) {
        std::memset(out.codes(), tables.identity, c.n);
    }
    for (; e; e >>= 1) {
        if (e & 1) compose(base, out, out);
        if (e > 1) compose(base, base, base);
    }
    return made;
}

// self *= other writes into the memory of self if nothing else holds it, such as an array that was read.
nb::object product_in_place(nb::object self, nb::handle other) {
    Clifford a, b;
    if (!both(self, other, a, b)) return self.attr("_imul_python")(other);
    Object& object = *nb::inst_ptr<Object>(self);
    a = b = Clifford{};
    release(self);
    if (!both(self, other, a, b)) return self.attr("_imul_python")(other);      // changed meanwhile
    a = Clifford{};                             // so that only b may share the memory, where other is self
    writable(object.core.data);
    compose(object.core, b, object.core);
    const nb::object old = written(object);
    return self;
}

nb::object inverse(nb::handle self) {
    if (snapshot(self).q > 3) return self.attr("_inverse_python")();
    const nb::object made = blank<Clifford>(self.type());
    const Clifford c = snapshot(self);
    need(c.data && c.q <= 3);
    Clifford& out = nb::inst_ptr<Object>(made)->core;
    out = empty_like(c);
    if (c.q == 2) {
        const std::size_t words = c.words();
        const U64* f = c.data->data();
        U64* to = out.data->data();
        for (std::size_t k = 0; k < words; ++k) {
            const U64 a = f[k], b = f[words + k], cc = f[2 * words + k], d = f[3 * words + k];
            const U64 r = f[4 * words + k], s = f[5 * words + k], y = (b | cc) & ~(a ^ d);
            to[k] = d;
            to[words + k] = b;
            to[2 * words + k] = cc;
            to[3 * words + k] = a;
            to[4 * words + k] = (r & d) ^ (s & cc) ^ (y & d & cc);
            to[5 * words + k] = (r & b) ^ (s & a) ^ (y & b & a);
        }
    } else {
        need(tables.inverses.size() == 216 && all_codes(c.codes(), c.n));
        const U8 *table = tables.inverses.data(), *from = c.codes();
        U8* to = out.codes();
        const std::size_t n = c.n;
        for (std::size_t k = 0; k < n; ++k) to[k] = table[from[k]];
    }
    return made;
}

// k in [0, n), or -1.
long long position(nb::handle index, std::size_t n) {
    int overflow = 0;
    long long k = PyLong_AsLongLongAndOverflow(index.ptr(), &overflow);
    const long long count = static_cast<long long>(n);
    if (overflow || k < -count || k >= count) return -1;
    return k < 0 ? k + count : k;
}

// One operation at q = 2 or 3 set to a name, from the six bits or the code of each name that Python gives; anything
// else goes to Python.
void set_item(nb::handle self, nb::handle index, nb::handle value, nb::handle bits_of, nb::handle codes_of) {
    if (PyLong_CheckExact(index.ptr()) && PyUnicode_CheckExact(value.ptr())) {
        release(self);
        hold(self);
        Object& object = *nb::inst_ptr<Object>(self);
        Clifford& c = object.core;                  // no Python code from here on
        PyObject* found = c.q <= 3 ? PyDict_GetItem(c.q == 2 ? bits_of.ptr() : codes_of.ptr(), value.ptr()) : nullptr;
        const long long k = found ? position(index, c.n) : -1;
        if (k >= 0) {
            const long given = PyLong_AsLong(found);
            writable(c.data);
            const nb::object old = written(object);     // let go of when the write is done
            if (c.q == 3) {
                c.codes()[k] = static_cast<U8>(given);
                return;
            }
            const U64 bit = U64{1} << (k % 64);
            U64* at = c.data->data() + k / 64;
            for (int row = 0; row < 6; ++row, at += c.words())
                *at = (given >> row) & 1 ? *at | bit : *at & ~bit;
            return;
        }
    }
    self.attr("_setitem_python")(index, value);
}

// Sets operation k, in range, to its parts (a, b, c, d, r, s), or at q = 3 to its code, all ints in range, which
// Python made of a name or a tableau.
void write_part(nb::handle self, std::size_t k, nb::tuple part) {
    U64 six[6] = {};
    const std::size_t count = part.size();
    need(count <= 6);
    for (std::size_t row = 0; row < count; ++row) six[row] = nb::cast<U64>(part[row]);
    release(self);
    hold(self);
    Object& object = *nb::inst_ptr<Object>(self);
    Clifford& c = object.core;                      // no Python code from here on
    need(k < c.n && count == (c.q == 3 ? 1 : 6));
    writable(c.data);
    const nb::object old = written(object);
    if (c.q == 3) {
        need(six[0] < 216);
        c.codes()[k] = static_cast<U8>(six[0]);
    } else if (c.q == 2) {
        const U64 bit = U64{1} << (k % 64);
        U64* at = c.data->data() + k / 64;
        for (int row = 0; row < 6; ++row, at += c.words()) *at = six[row] ? *at | bit : *at & ~bit;
    } else {
        for (std::size_t row = 0; row < 6; ++row) c.data->data()[row * c.n + k] = six[row];
    }
}

const PyType_Slot core_slots[] = {{Py_tp_new, reinterpret_cast<void*>(&core_new<Clifford>)}, {0, nullptr}};

}  // namespace

void bind_clifford_string(nb::module_& m) {
    using namespace nb::literals;
    m.def("clifford_then_qubits", &then_qubits, "first"_a.noconvert(), "second"_a.noconvert(), "out"_a.noconvert());
    m.def("clifford_then_codes", &then_codes, "first"_a.noconvert(), "second"_a.noconvert(), "table"_a.noconvert(),
          "out"_a.noconvert());
    m.def("clifford_then_mod", &then_mod, "first"_a.noconvert(), "second"_a.noconvert(), "q"_a, "out"_a.noconvert());
    m.def("clifford_tables", [](Codes products, Codes inverses) {
        need(products.shape(0) == 216 * 216 && inverses.shape(0) == 216);
        tables.products.assign(products.data(), products.data() + products.shape(0));
        tables.inverses.assign(inverses.data(), inverses.data() + inverses.shape(0));
        // The one code that is its own product and leaves the first code as it is.
        for (std::size_t k = 0; k < 216; ++k)
            if (tables.products[k * 216] == 0 && tables.products[k * 216 + k] == k) tables.identity = static_cast<U8>(k);
    });
    // The six bits of each name of an operation on a qubit, as one int; filled by Python before the first use.
    static PyObject* names = PyDict_New();
    m.attr("clifford_names") = nb::borrow(names);
    static PyObject* codes3 = PyDict_New();
    m.attr("clifford_codes3") = nb::borrow(codes3);

    nb::class_<Object>(m, "CliffordCore", nb::type_slots(core_slots))
        .def("__mul__", &product_of, nb::is_operator())
        .def("__imul__", &product_in_place, nb::is_operator())
        .def("__eq__", [](nb::handle self, nb::handle other) -> nb::object {
            if (!nb::isinstance<Object>(other)) return nb::borrow(Py_NotImplemented);
            Clifford a, b;
            if (!both(self, other, a, b)) return nb::bool_(false);
            return nb::bool_(!a.bytes() || !std::memcmp(a.data->data(), b.data->data(), a.bytes()));
        }, nb::is_operator())
        .def("__len__", [](nb::handle self) -> std::size_t {
            const Object& object = *nb::inst_ptr<Object>(self);
            if (object.core.data) return object.core.n;
            return nb::cast<std::size_t>(value(self)[1]);
        })
        .def_prop_rw("dimension", [](nb::handle self) -> nb::object {
                         const Object& object = *nb::inst_ptr<Object>(self);
                         if (object.core.data) return nb::int_(object.core.q);
                         return value(self)[0];
                     },
                     [](nb::handle, nb::handle) {
                         throw nb::attribute_error("a CliffordString's dimension cannot be assigned; make a new string.");
                     },
                     nb::for_setter(nb::arg("value").none()))
        .def("__setitem__", [](nb::handle self, nb::handle index, nb::handle value) {
            set_item(self, index, value, names, codes3);
        }, nb::arg("index"), nb::arg("value").none())
        .def("copy", [](nb::handle self) {
            const nb::object made = blank<Clifford>(self.type());
            const Clifford c = snapshot(self);
            Clifford& out = nb::inst_ptr<Object>(made)->core;
            out = empty_like(c);
            if (c.bytes()) std::memcpy(out.data->data(), c.data->data(), c.bytes());
            return made;
        })
        .def("inverse", &inverse, "The inverse of each operation.")
        .def("__pow__", [](nb::handle self, nb::handle exponent) { return power(self, exponent); }, nb::is_operator())
        // (a, b, c, d, r, s) of operation k, which is in range, at q = 2 and above 3, and its code at q = 3.
        .def("_part", [](nb::handle self, std::size_t k) -> nb::object {
            const Clifford c = snapshot(self);
            need(c.data && k < c.n);
            if (c.q == 3) return nb::int_(c.codes()[k]);
            U64 six[6];
            for (std::size_t row = 0; row < 6; ++row)
                six[row] = c.q == 2 ? (c.data->data()[row * c.words() + k / 64] >> (k % 64)) & 1
                                    : c.data->data()[row * c.n + k];
            nb::list made;
            for (const U64 one : six) made.append(one);
            return std::move(made);
        })
        .def("_write_part", &write_part)
        .def("_replace", [](nb::handle self, nb::handle old, nb::handle made) {
            return replace<Clifford>(self, old, made);
        })
        // A new string that shares the memory of this one, which either copies before it writes.
        .def("_shared", [](nb::handle self) {
            const nb::object made = blank<Clifford>(self.type());
            nb::inst_ptr<Object>(made)->core = snapshot(self);
            return made;
        })
        .def("_read", &value)
        .def("_put", [](nb::handle self, nb::handle made) { put<Clifford>(self, made); });
}

}  // namespace sdim_native
