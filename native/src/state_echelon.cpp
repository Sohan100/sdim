// The unique form of a stabilizer state: `sdim._folded_reference._echelon` in C++, with the same bytes.
//
// The generators are the columns of x and z, with phases ph.  Row reduction with the X powers first gives
// one form per state, and the destabilizers take the inverse steps, so each still pairs with its generator.

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <utility>
#include <vector>

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>

#include "compile.hpp"

namespace nb = nanobind;
using namespace nb::literals;

namespace {

using I64 = std::int64_t;
using U64 = std::uint64_t;
using Matrix = nb::ndarray<I64, nb::ndim<2>, nb::c_contig, nb::device::cpu>;
using Vector = nb::ndarray<I64, nb::ndim<1>, nb::c_contig, nb::device::cpu>;

// q = 2 with 64 generators' entries to a word: phases mod 4, w^2 = -1.
void echelon_bits(I64* x, I64* z, I64* ph, I64* dx, I64* dz, std::size_t n) {
    const std::size_t words = (n + 63) / 64;
    // One line per generator: X words, Z words, then those of its destabilizer.
    std::vector<U64> lines(4 * words * n, 0);
    I64* blocks[4] = {x, z, dx, dz};
    for (std::size_t k = 0; k < 4; ++k)
        for (std::size_t r = 0; r < n; ++r)
            for (std::size_t i = 0; i < n; ++i)
                if (blocks[k][r * n + i])
                    lines[i * 4 * words + k * words + r / 64] |= U64{1} << (r % 64);
    std::size_t top = 0;
    for (std::size_t col = 0; col < 2 * n && top < n; ++col) {
        const std::size_t word = (col < n ? 0 : words) + (col % n) / 64;
        const U64 bit = U64{1} << ((col % n) % 64);
        std::size_t at = top;
        while (at < n && !(lines[at * 4 * words + word] & bit))
            ++at;
        if (at == n)
            continue;
        U64* pivot = &lines[top * 4 * words];
        if (at != top) {
            std::swap_ranges(pivot, pivot + 4 * words, &lines[at * 4 * words]);
            std::swap(ph[at], ph[top]);
        }
        for (std::size_t i = 0; i < n; ++i) {
            U64* line = &lines[i * 4 * words];
            if (i == top || !(line[word] & bit))
                continue;
            U64 cross = 0;          // the parity of the Z powers of i on the X powers of `top`
            for (std::size_t w = 0; w < words; ++w)
                cross ^= line[words + w] & pivot[w];
            cross ^= cross >> 32, cross ^= cross >> 16, cross ^= cross >> 8;
            cross ^= cross >> 4, cross ^= cross >> 2, cross ^= cross >> 1;
            ph[i] = (ph[i] + ph[top] + 2 * static_cast<I64>(cross & 1)) & 3;
            for (std::size_t w = 0; w < 2 * words; ++w) {
                line[w] ^= pivot[w];
                pivot[2 * words + w] ^= line[2 * words + w];
            }
        }
        ++top;
    }
    for (std::size_t k = 0; k < 4; ++k)
        for (std::size_t r = 0; r < n; ++r)
            for (std::size_t i = 0; i < n; ++i)
                blocks[k][r * n + i] = lines[i * 4 * words + k * words + r / 64] >> (r % 64) & 1;
}

// Odd q below 2**31.  Entry is wide enough for a product of two residues plus a residue.
template <class Entry>
void echelon_mod(I64* x, I64* z, I64* ph, I64* dx, I64* dz, std::size_t n, I64 d) {
    const std::size_t width = 2 * n;
    const Entry q = static_cast<Entry>(d);
    std::vector<Entry> lines(2 * width * n);
    std::vector<std::size_t> used;
    std::vector<U64> sums(width);
    I64* blocks[4] = {x, z, dx, dz};
    for (std::size_t k = 0; k < 4; ++k)
        for (std::size_t r = 0; r < n; ++r)
            for (std::size_t i = 0; i < n; ++i)
                lines[i * 2 * width + k * n + r] = static_cast<Entry>(blocks[k][r * n + i]);
    const auto dot = [&](const Entry* zs, const Entry* xs) {
        U64 sum = 0;
        for (std::size_t r = 0; r < n; ++r)
            if (zs[r] && xs[r])
                sum = (sum + static_cast<U64>(zs[r]) * static_cast<U64>(xs[r])) % static_cast<U64>(d);
        return static_cast<I64>(sum);
    };
    std::size_t top = 0;
    for (std::size_t col = 0; col < width && top < n; ++col) {
        std::size_t at = top;
        while (at < n && !lines[at * 2 * width + col])
            ++at;
        if (at == n)
            continue;
        Entry* pivot = &lines[top * 2 * width];
        if (at != top) {
            std::swap_ranges(pivot, pivot + 2 * width, &lines[at * 2 * width]);
            std::swap(ph[at], ph[top]);
        }
        I64 own = dot(pivot + n, pivot);
        const Entry lead = pivot[col];
        if (lead != 1) {
            // The generator to the power e = 1 / lead, its destabilizer to the power lead.
            I64 a = static_cast<I64>(lead), b = d, e = 1, s = 0;
            while (b) {
                const I64 t = a / b;
                a = std::exchange(b, a - t * b);
                e = std::exchange(s, e - t * s);
            }
            e = (e % d + d) % d;
            ph[top] = (e * ph[top] % d + e * (e - 1) / 2 % d * own) % d;
            own = e * e % d * own % d;
            const Entry power = static_cast<Entry>(e);
            for (std::size_t r = 0; r < width; ++r) {
                pivot[r] = pivot[r] * power % q;
                pivot[width + r] = pivot[width + r] * lead % q;
            }
        }
        used.clear();
        for (std::size_t r = 0; r < width; ++r)
            if (pivot[r])
                used.push_back(r);
        // The destabilizer's sum over the generators, reduced once at the end where it fits: below
        // 2**16 every product is below 2**32.
        constexpr bool late = sizeof(Entry) == 4;
        for (std::size_t r = 0; r < width; ++r)
            sums[r] = pivot[width + r];
        for (std::size_t i = 0; i < n; ++i) {
            Entry* line = &lines[i * 2 * width];
            if (i == top || !line[col])
                continue;
            // Generator i times generator `top` to the power e, which clears this column.
            const Entry back = line[col], power = q - back;
            const I64 e = static_cast<I64>(power);
            const I64 cross = dot(line + n, pivot);
            const I64 phase = e * ph[top] % d + (e * (e - 1) / 2 % d * own % d + cross * e % d) % d;
            ph[i] = (ph[i] + phase) % d;
            for (const std::size_t r : used)
                line[r] = (line[r] + power * pivot[r]) % q;
            if constexpr (late) {
                for (std::size_t r = 0; r < width; ++r)
                    sums[r] += static_cast<U64>(back) * line[width + r];
            } else {
                for (std::size_t r = 0; r < width; ++r)
                    if (line[width + r])
                        sums[r] = (sums[r] + back * line[width + r]) % q;
            }
        }
        for (std::size_t r = 0; r < width; ++r)
            pivot[width + r] = static_cast<Entry>(sums[r] < static_cast<U64>(d) ? sums[r] : sums[r] % static_cast<U64>(d));
        ++top;
    }
    for (std::size_t k = 0; k < 4; ++k)
        for (std::size_t r = 0; r < n; ++r)
            for (std::size_t i = 0; i < n; ++i)
                blocks[k][r * n + i] = static_cast<I64>(lines[i * 2 * width + k * n + r]);
}

void state_echelon(Matrix x, Matrix z, Vector ph, Matrix dx, Matrix dz, I64 d, I64 order, I64 po) {
    const std::size_t n = x.shape(0);
    for (const Matrix* m : {&x, &z, &dx, &dz})
        if (m->shape(0) != n || m->shape(1) != n)
            throw std::invalid_argument("the matrices must be square and of one size");
    if (ph.shape(0) != n)
        throw std::invalid_argument("one phase per generator");
    if (d < 2 || d >= (I64{1} << 31) || (d > 2 && d % 2 == 0) || order != (d == 2 ? 4 : d) || po != (d == 2 ? 2 : 1))
        throw std::invalid_argument("d must be a prime below 2**31, with its phase order");
    for (const Matrix* m : {&x, &z, &dx, &dz})
        for (std::size_t i = 0; i < n * n; ++i)
            if (m->data()[i] < 0 || m->data()[i] >= d)
                throw std::invalid_argument("the powers must be reduced");
    for (std::size_t i = 0; i < n; ++i)
        if (ph.data()[i] < 0 || ph.data()[i] >= order)
            throw std::invalid_argument("the phases must be reduced");
    nb::gil_scoped_release nogil;
    if (d == 2)
        echelon_bits(x.data(), z.data(), ph.data(), dx.data(), dz.data(), n);
    else if (d < (1 << 16))
        echelon_mod<std::uint32_t>(x.data(), z.data(), ph.data(), dx.data(), dz.data(), n, d);
    else
        echelon_mod<U64>(x.data(), z.data(), ph.data(), dx.data(), dz.data(), n, d);
}

}  // namespace

namespace sdim_native {

void bind_state_echelon(nb::module_& m) {
    m.def("state_echelon", &state_echelon, "x"_a.noconvert(), "z"_a.noconvert(), "ph"_a.noconvert(),
          "dx"_a.noconvert(), "dz"_a.noconvert(), "d"_a, "order"_a, "po"_a,
          "Puts the stabilizers of a tableau in reduced echelon form, in place, as "
          "sdim._folded_reference._echelon does, and the destabilizers with them.");
}

}  // namespace sdim_native
