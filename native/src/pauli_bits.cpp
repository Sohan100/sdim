// Qubit Pauli strings as rows of bits, x and z, 64 qubits to a word and zeros after the last: the native twins of
// the operations of sdim/_pauli_string.py at q = 2.

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>

#include <bit>
#include <cstddef>
#include <cstdint>

namespace nb = nanobind;

namespace sdim_native {
namespace {

using U64 = std::uint64_t;
using I64 = std::int64_t;
using Words = nb::ndarray<const U64, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
using Rows = nb::ndarray<U64, nb::shape<2, -1>, nb::c_contig, nb::device::cpu>;
using Labels = nb::ndarray<const I64, nb::ndim<1>, nb::device::cpu>;
using LabelsOut = nb::ndarray<I64, nb::ndim<1>, nb::c_contig, nb::device::cpu>;

void need(bool good) {
    if (!good) throw nb::value_error("the rows of a Pauli string have the wrong lengths");
}

// The words of a contiguous buffer.  A string's product is short, and nanobind's arrays take longer to make than
// it takes.
struct Buffer {
    Py_buffer view{};
    bool held = false;
    Buffer(nb::handle array, int flags) {
        if (PyObject_GetBuffer(array.ptr(), &view, flags) != 0) throw nb::python_error();
        held = true;
    }
    ~Buffer() {
        if (held) PyBuffer_Release(&view);
    }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
};

// x1 ^ x2 and z1 ^ z2 into the two rows of out, and the parity of the number of qubits with z1 and x2: the product
// is (-1) to that number times the two phases.  All are uint64, x and z of `words` words and out of twice as many.
int product(nb::handle x1, nb::handle z1, nb::handle x2, nb::handle z2, nb::handle out_) {
    const Buffer a_(x1, PyBUF_C_CONTIGUOUS), b_(z1, PyBUF_C_CONTIGUOUS), c_(x2, PyBUF_C_CONTIGUOUS),
        d_(z2, PyBUF_C_CONTIGUOUS), out(out_, PyBUF_C_CONTIGUOUS | PyBUF_WRITABLE);
    const Py_ssize_t bytes = a_.view.len;
    need(bytes % 8 == 0 && b_.view.len == bytes && c_.view.len == bytes && d_.view.len == bytes &&
         out.view.len == 2 * bytes);
    const std::size_t words = static_cast<std::size_t>(bytes / 8);
    const U64 *a = static_cast<const U64*>(a_.view.buf), *b = static_cast<const U64*>(b_.view.buf);
    const U64 *c = static_cast<const U64*>(c_.view.buf), *d = static_cast<const U64*>(d_.view.buf);
    U64 *x = static_cast<U64*>(out.view.buf), *z = x + words;
    U64 carried = 0;
    for (std::size_t k = 0; k < words; ++k) {
        x[k] = a[k] ^ c[k];
        z[k] = b[k] ^ d[k];
        carried ^= b[k] & c[k];
    }
    return std::popcount(carried) & 1;
}

// 1 if the two strings anticommute.
int commutator(Words x1, Words z1, Words x2, Words z2) {
    const std::size_t words = x1.shape(0);
    need(z1.shape(0) == words && x2.shape(0) == words && z2.shape(0) == words);
    const U64 *a = x1.data(), *b = z1.data(), *c = x2.data(), *d = z2.data();
    U64 all = 0;
    for (std::size_t k = 0; k < words; ++k) all ^= (b[k] & c[k]) ^ (a[k] & d[k]);
    return std::popcount(all) & 1;
}

// The bits of x and z, int64 0 or 1 with any stride.
void pack(Labels x, Labels z, Rows out) {
    const std::size_t n = x.shape(0), words = out.shape(1);
    need(z.shape(0) == n && words == (n + 63) / 64);
    const Labels* parts[2] = {&x, &z};
    for (std::size_t part = 0; part < 2; ++part) {
        const I64* from = parts[part]->data();
        const auto step = parts[part]->stride(0);
        U64* to = out.data() + part * words;
        for (std::size_t w = 0; w < words; ++w) {
            const std::size_t first = 64 * w, count = n - first < 64 ? n - first : 64;
            // The low bits as bytes, which compilers do a vector at a time, then eight bytes at once: the product
            // puts bit 0 of byte k at bit 56 + k.
            std::uint8_t low[64] = {};
            for (std::size_t k = 0; k < count; ++k)
                low[k] = static_cast<std::uint8_t>(from[static_cast<std::ptrdiff_t>(first + k) * step] & 1);
            U64 made = 0;
            for (std::size_t byte = 0; byte < 8; ++byte) {
                U64 eight = 0;
                for (std::size_t k = 0; k < 8; ++k) eight |= static_cast<U64>(low[8 * byte + k]) << (8 * k);
                made |= ((eight * 0x0102040810204080ULL) >> 56) << (8 * byte);
            }
            to[w] = made;
        }
    }
}

void unpack(Words row, LabelsOut out) {
    const std::size_t n = out.shape(0);
    need(row.shape(0) == (n + 63) / 64);
    const U64* from = row.data();
    I64* to = out.data();
    for (std::size_t k = 0; k < n; ++k) to[k] = static_cast<I64>((from[k >> 6] >> (k & 63)) & 1);
}

}  // namespace

void bind_pauli_bits(nb::module_& m) {
    using namespace nb::literals;
    m.def("pauli_bits_product", &product);
    m.def("pauli_bits_commutator", &commutator, "x1"_a.noconvert(), "z1"_a.noconvert(), "x2"_a.noconvert(),
          "z2"_a.noconvert());
    m.def("pauli_bits_pack", &pack, "x"_a.noconvert(), "z"_a.noconvert(), "out"_a.noconvert());
    m.def("pauli_bits_unpack", &unpack, "row"_a.noconvert(), "out"_a.noconvert());
}

}  // namespace sdim_native
