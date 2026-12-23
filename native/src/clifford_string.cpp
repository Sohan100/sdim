// Products of strings of one-qudit Cliffords, the native twin of the kernels of sdim/_clifford_string.py, which
// has the formulas.  An operation is a matrix [[a, b], [c, d]] of SL(2, Z_q) and two phases r, s.  `first` is
// the left factor of the operator product and `second` acts before it.

#include "u128.hpp"

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>

#include <cstddef>
#include <cstdint>

namespace nb = nanobind;

namespace sdim_native {
namespace {

using U8 = std::uint8_t;
using U64 = std::uint64_t;
using I64 = std::int64_t;
template <class T>
using Planes = nb::ndarray<const T, nb::shape<6, -1>, nb::c_contig, nb::device::cpu>;
template <class T>
using PlanesOut = nb::ndarray<T, nb::shape<6, -1>, nb::c_contig, nb::device::cpu>;
using Codes = nb::ndarray<const U8, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
using CodesOut = nb::ndarray<U8, nb::ndim<1>, nb::c_contig, nb::device::cpu>;

void need(bool good) {
    if (!good) throw nb::value_error("the arrays of a Clifford string have the wrong sizes");
}

// q = 2: a bit of each of the six per qubit, 64 qubits to a word.
void then_qubits(Planes<U64> first_, Planes<U64> second_, PlanesOut<U64> out_) {
    const std::size_t words = first_.shape(1);
    need(second_.shape(1) == words && out_.shape(1) == words);
    const U64 *f = first_.data(), *g = second_.data();
    U64* out = out_.data();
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
void then_mod(Planes<I64> first_, Planes<I64> second_, U64 q, PlanesOut<I64> out_) {
    const std::size_t n = first_.shape(1);
    need(second_.shape(1) == n && out_.shape(1) == n && q >= 2 && q < (U64{1} << 31));
    const I64 *f = first_.data(), *g = second_.data();
    I64* out = out_.data();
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

}  // namespace

void bind_clifford_string(nb::module_& m) {
    using namespace nb::literals;
    m.def("clifford_then_qubits", &then_qubits, "first"_a.noconvert(), "second"_a.noconvert(), "out"_a.noconvert());
    m.def("clifford_then_codes", &then_codes, "first"_a.noconvert(), "second"_a.noconvert(), "table"_a.noconvert(),
          "out"_a.noconvert());
    m.def("clifford_then_mod", &then_mod, "first"_a.noconvert(), "second"_a.noconvert(), "q"_a, "out"_a.noconvert());
}

}  // namespace sdim_native
