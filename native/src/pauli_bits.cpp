// Qubit Pauli strings as rows of bits, x and z, 64 qubits to a word and zeros after the last: the native twins of
// the operations of sdim/_pauli_string.py at q = 2.

#include "held_array.hpp"

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>

#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace nb = nanobind;

namespace sdim_native {
namespace {

using U64 = std::uint64_t;
using I64 = std::int64_t;
using Words = nb::ndarray<const U64, nb::ndim<1>, nb::c_contig, nb::device::cpu, as_given>;
using Rows = nb::ndarray<U64, nb::shape<2, -1>, nb::c_contig, nb::device::cpu, as_given>;
using Labels = nb::ndarray<const I64, nb::ndim<1>, nb::device::cpu, as_given>;
using LabelsOut = nb::ndarray<I64, nb::ndim<1>, nb::c_contig, nb::device::cpu, as_given>;

// NumPy arrays may be misaligned, which the loops over words must not be given.
bool aligned(const void* at) { return reinterpret_cast<std::uintptr_t>(at) % 8 == 0; }

void need(bool good) {
    if (!good) throw nb::value_error("the rows of a Pauli string have the wrong lengths or are misaligned");
}

// 1 if the two strings anticommute.
int commutator(Words x1, Words z1, Words x2, Words z2) {
    const std::size_t words = x1.shape(0);
    need(z1.shape(0) == words && x2.shape(0) == words && z2.shape(0) == words && aligned(x1.data()) &&
         aligned(z1.data()) && aligned(x2.data()) && aligned(z2.data()));
    const U64 *a = x1.data(), *b = z1.data(), *c = x2.data(), *d = z2.data();
    U64 all = 0;
    for (std::size_t k = 0; k < words; ++k) all ^= (b[k] & c[k]) ^ (a[k] & d[k]);
    return std::popcount(all) & 1;
}

// The bits of x and z, int64 0 or 1 with any stride.
void pack(Labels x, Labels z, Rows out) {
    const std::size_t n = x.shape(0), words = out.shape(1);
    need(z.shape(0) == n && words == (n + 63) / 64 && aligned(x.data()) && aligned(z.data()) && aligned(out.data()));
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
    need(row.shape(0) == (n + 63) / 64 && aligned(row.data()) && aligned(out.data()));
    const U64* from = row.data();
    I64* to = out.data();
    for (std::size_t k = 0; k < n; ++k) to[k] = static_cast<I64>((from[k >> 6] >> (k & 63)) & 1);
}

constexpr U64 kLows = 0x0101010101010101ULL;

// x + 2 z of each qubit in a byte, as the kernels for one string take them.
void states(HeldArray<const U64> x, HeldArray<const U64> z, HeldArray<std::uint8_t> out) {
    const std::size_t n = out.shape(0);
    need(x.shape(0) == (n + 63) / 64 && z.shape(0) == x.shape(0));
    // Bit k of a byte as byte k, 0 or 1.
    const auto spread = [](U64 byte) { return (((byte * kLows & 0x8040201008040201ULL) + 0x7F7F7F7F7F7F7F7FULL) >> 7) & kLows; };
    for (std::size_t k = 0; k < n; k += 8) {
        const std::size_t word = k / 64, shift = k % 64;
        const U64 eight = spread(x.data()[word] >> shift & 255) | spread(z.data()[word] >> shift & 255) << 1;
        std::uint8_t bytes[8];
        for (int i = 0; i < 8; ++i) bytes[i] = static_cast<std::uint8_t>(eight >> (8 * i));
        std::memcpy(out.data() + k, bytes, n - k < 8 ? n - k : 8);
    }
}

// The way back, with x in the first row of `out` and z in the second. Returns the number of Y.
I64 of_states(HeldArray<const std::uint8_t> state, HeldArray<U64, 2> out) {
    const std::size_t n = state.shape(0), words = out.shape(1);
    need(out.shape(0) == 2 && words == (n + 63) / 64);
    U64 *x = out.data(), *z = x + words;
    I64 both = 0;
    for (std::size_t w = 0; w < words; ++w) {
        x[w] = z[w] = 0;
        for (std::size_t k = 64 * w; k < n && k < 64 * w + 64; k += 8) {
            std::uint8_t bytes[8] = {};
            std::memcpy(bytes, state.data() + k, n - k < 8 ? n - k : 8);
            U64 eight = 0;
            for (int i = 0; i < 8; ++i) eight |= static_cast<U64>(bytes[i]) << (8 * i);
            const auto gather = [](U64 lows) { return ((lows & kLows) * 0x0102040810204080ULL) >> 56; };
            x[w] |= gather(eight) << (k % 64);
            z[w] |= gather(eight >> 1) << (k % 64);
        }
        both += std::popcount(x[w] & z[w]);
    }
    return both;
}

}  // namespace

void bind_pauli_bits(nb::module_& m) {
    using namespace nb::literals;
    m.def("pauli_bits_commutator", &commutator, "x1"_a.noconvert(), "z1"_a.noconvert(), "x2"_a.noconvert(),
          "z2"_a.noconvert());
    m.def("pauli_bits_pack", &pack, "x"_a.noconvert(), "z"_a.noconvert(), "out"_a.noconvert());
    m.def("pauli_bits_states", &states);
    m.def("pauli_bits_of_states", &of_states);
    m.def("pauli_bits_unpack", &unpack, "row"_a.noconvert(), "out"_a.noconvert());
}

}  // namespace sdim_native
