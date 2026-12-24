// How far strings spread in a circuit, for the choice of a sampler in sdim/_form_shots.py.
//
// We take kStrings strings Z of single qudits back through the longest stretch of gates without a measurement, and count
// the qudits that they then act on. The numba twin is spread in sdim/_form_shots.py, and both give the same number.
#include "compile.hpp"

#include <nanobind/ndarray.h>

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <utility>
#include <vector>

namespace nb = nanobind;

namespace sdim_native {
namespace {

using Column = nb::ndarray<const int64_t, nb::ndim<1>, nb::c_contig, nb::device::cpu>;

constexpr int kStrings = 32;

struct Part {
    uint32_t v[kStrings];
};

// to += c from
void add(Part& to, const Part& from, uint64_t c, uint64_t q) {
    const auto m = static_cast<uint32_t>(q);
    if (c == 1) {
        for (int s = 0; s < kStrings; ++s) {
            const uint32_t sum = to.v[s] + from.v[s];
            to.v[s] = std::min(sum, sum - m);
        }
    } else {        // c = q - 1
        for (int s = 0; s < kStrings; ++s) {
            const uint32_t sum = to.v[s] - from.v[s];
            to.v[s] = std::min(sum, sum + m);
        }
    }
}

void scale(Part& part, uint64_t c, uint64_t q) {
    for (uint32_t& v : part.v) v = static_cast<uint32_t>(v * c % q);
}

int64_t record_spread(int64_t n, int64_t q_, Column ends, Column gates, Column qudits, Column targets, Column first, Column second) {
    const size_t rows = gates.shape(0), size = qudits.shape(0);
    if (n < 1 || q_ < 2 || q_ >= int64_t{1} << 31 || ends.shape(0) != rows || targets.shape(0) != size || first.shape(0) != rows ||
        second.shape(0) != rows) {
        throw std::invalid_argument("record_spread: the arrays do not belong together");
    }
    const auto q = static_cast<uint64_t>(q_);
    const auto less = q - 1;
    // The rows low .. high - 1 are the longest stretch.
    size_t low = 0, high = 0, from = 0;
    int64_t most = 0, count = 0, at = 0;
    for (size_t r = 0; r < rows; ++r) {
        const int64_t gate = gates.data()[r], next = ends.data()[r];
        if (next < at || next > static_cast<int64_t>(size)) throw std::invalid_argument("record_spread: the ends are not in order");
        if (gate >= 14 && gate <= 16) {
            from = r + 1;
            count = 0;
        } else if ((gate >= 1 && gate <= 13) || gate == 22) {
            const bool two = gate >= 9 && gate <= 13;
            for (int64_t i = at; i < next; ++i) {
                const int64_t a = qudits.data()[i], b = targets.data()[i];
                if (a < 0 || a >= n || (two && (b < 0 || b >= n || a == b))) return 0;
            }
            count += next - at;
            if (count > most) most = count, low = from, high = r + 1;
        }
        at = next;
    }
    std::vector<Part> x(static_cast<size_t>(n), Part{}), z(static_cast<size_t>(n), Part{});
    for (int s = 0; s < kStrings; ++s) z[static_cast<size_t>(s * n / kStrings)].v[s] = 1;
    for (size_t r = high; r-- > low;) {
        const int64_t gate = gates.data()[r], begin = r ? ends.data()[r - 1] : 0;
        for (int64_t i = ends.data()[r]; i-- > begin;) {
            const auto a = static_cast<size_t>(qudits.data()[i]), b = static_cast<size_t>(targets.data()[i]);
            switch (gate) {
                case 5:
                    std::swap(x[a], z[a]);
                    scale(x[a], less, q);
                    break;
                case 6:
                    std::swap(x[a], z[a]);
                    scale(z[a], less, q);
                    break;
                case 7: add(z[a], x[a], 1, q); break;
                case 8: add(z[a], x[a], less, q); break;
                case 9:
                case 10:
                    add(z[a], z[b], gate == 9 ? 1 : less, q);
                    add(x[b], x[a], gate == 9 ? less : 1, q);
                    break;
                case 11:
                case 12:
                    add(z[a], x[b], gate == 11 ? 1 : less, q);
                    add(z[b], x[a], gate == 11 ? 1 : less, q);
                    break;
                case 13:
                    std::swap(x[a], x[b]);
                    std::swap(z[a], z[b]);
                    break;
                case 22:
                    scale(z[a], static_cast<uint64_t>(first.data()[r]), q);
                    scale(x[a], static_cast<uint64_t>(second.data()[r]), q);
                    break;
                default: break;
            }
        }
    }
    int64_t sum = 0;
    for (size_t a = 0; a < static_cast<size_t>(n); ++a) {
        for (int s = 0; s < kStrings; ++s) sum += (x[a].v[s] | z[a].v[s]) != 0;
    }
    return sum;
}

}  // namespace

void bind_record_spread(nb::module_& m) { m.def("record_spread", &record_spread); }

}  // namespace sdim_native
