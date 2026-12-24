// The kernels of shepherd's "pymatching" decoder at q > 2 (and of its lift at q = 2), in C++:
// `_distinct_events` (with `_fired_events`, `_event_hashes` and `_first_equal`) and `_lift_pass`
// of shepherd/src/shepherd/decoders/pymatching_binarized_qudit_syndromes.py.
//
// Each returns what its numba kernel returns, with the same dtypes, and leaves the arrays it
// updates as that kernel does, errors included. The numba kernels stay the fallback (no extension,
// an older one, or SDIM_NO_NATIVE). Every allocation comes before the first write, so a
// std::bad_alloc (a MemoryError in Python) leaves the arguments as they were. Indices that would
// read or write outside an array raise ValueError. Both hold the GIL and keep no state.
#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>

#include <algorithm>
#include <bit>
#include <cstdint>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <utility>
#include <vector>

#include "compile.hpp"
#include "cpu.hpp"
#include "numpy_out.hpp"

#if defined(__x86_64__) || defined(_M_X64)
#define SDIM_LIFT_X86 1
#include <immintrin.h>
#if defined(__GNUC__) || defined(__clang__)
#define SDIM_LIFT_TARGET(x) __attribute__((target(x)))
#else
#define SDIM_LIFT_TARGET(x)
#endif
#endif

namespace nb = nanobind;
using namespace nb::literals;

namespace {

using I64In1 = nb::ndarray<const int64_t, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
using I64In2 = nb::ndarray<const int64_t, nb::ndim<2>, nb::c_contig, nb::device::cpu>;
using I64Out1 = nb::ndarray<int64_t, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
using I64Out2 = nb::ndarray<int64_t, nb::ndim<2>, nb::c_contig, nb::device::cpu>;
using BoolIn1 = nb::ndarray<const bool, nb::ndim<1>, nb::c_contig, nb::device::cpu>;

constexpr int64_t kOk = 0, kNoEdge = 1, kNotInvertible = 2;

[[noreturn]] void outside(const char* what) { throw std::invalid_argument(what); }

// The fired nodes of a row (those with match[t] and row[t] non-zero) in increasing order: how many
// there are, and, when `events` is not null, the first `room` of them written to it. One version
// per instruction set, chosen once by row_events_kernel.
using RowEvents = int64_t (*)(const int64_t* row, const uint8_t* match, int64_t nodes, int64_t* events, int64_t room);

int64_t row_events_scalar_from(const int64_t* row, const uint8_t* match, int64_t t, int64_t nodes, int64_t* events,
                               int64_t room, int64_t found) {
    if (events == nullptr) {
        for (; t < nodes; ++t) found += static_cast<int64_t>(match[t] != 0) & (row[t] != 0);
    } else {
        for (; t < nodes && found < room; ++t) {
            events[found] = t;
            found += (match[t] != 0) & (row[t] != 0);
        }
    }
    return found;
}

int64_t row_events_scalar(const int64_t* row, const uint8_t* match, int64_t nodes, int64_t* events, int64_t room) {
    return row_events_scalar_from(row, match, 0, nodes, events, room, 0);
}

#ifdef SDIM_LIFT_X86
SDIM_LIFT_TARGET("avx2")
int64_t row_events_avx2(const int64_t* row, const uint8_t* match, int64_t nodes, int64_t* events, int64_t room) {
    const __m256i zero = _mm256_setzero_si256();
    int64_t t = 0, found = 0;
    for (; t + 8 <= nodes; t += 8) {
        const __m256i low = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(row + t));
        const __m256i high = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(row + t + 4));
        const __m256i both = _mm256_or_si256(low, high);
        if (_mm256_testz_si256(both, both)) continue;  // most rows are mostly zero
        unsigned bits = static_cast<unsigned>(_mm256_movemask_pd(_mm256_castsi256_pd(_mm256_cmpeq_epi64(low, zero))));
        bits |= static_cast<unsigned>(_mm256_movemask_pd(_mm256_castsi256_pd(_mm256_cmpeq_epi64(high, zero)))) << 4;
        const __m128i flags = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(match + t));
        bits |= static_cast<unsigned>(_mm_movemask_epi8(_mm_cmpeq_epi8(flags, _mm_setzero_si128())));
        for (bits = ~bits & 0xffu; bits != 0; bits &= bits - 1) {
            if (events != nullptr) {
                if (found >= room) return found;
                events[found] = t + std::countr_zero(bits);
            }
            ++found;
        }
    }
    return row_events_scalar_from(row, match, t, nodes, events, room, found);
}

SDIM_LIFT_TARGET("avx512f")
int64_t row_events_avx512(const int64_t* row, const uint8_t* match, int64_t nodes, int64_t* events, int64_t room) {
    const __m512i eight = _mm512_set1_epi64(8);
    __m512i at = _mm512_setr_epi64(0, 1, 2, 3, 4, 5, 6, 7);
    int64_t t = 0, found = 0;
    for (; t + 8 <= nodes; t += 8, at = _mm512_add_epi64(at, eight)) {
        const __m512i values = _mm512_loadu_si512(row + t);
        const __mmask8 nonzero = _mm512_test_epi64_mask(values, values);
        if (nonzero == 0) continue;
        const __m512i flags = _mm512_cvtepu8_epi64(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(match + t)));
        const __mmask8 fired = _mm512_mask_test_epi64_mask(nonzero, flags, flags);
        const int64_t count = std::popcount(static_cast<unsigned>(fired));
        if (events != nullptr) {
            if (found + count > room) return found;
            _mm512_mask_compressstoreu_epi64(events + found, fired, at);
        }
        found += count;
    }
    return row_events_scalar_from(row, match, t, nodes, events, room, found);
}
#endif

RowEvents row_events_kernel() {
#ifdef SDIM_LIFT_X86
    switch (sdim_native::best_isa()) {
        case sdim_native::Isa::avx512: return row_events_avx512;
        case sdim_native::Isa::avx2: return row_events_avx2;
        default: break;
    }
#endif
    return row_events_scalar;
}

nb::tuple distinct_events(I64In2 residuals, I64In1 active, BoolIn1 matchable) {
    const int64_t rows = static_cast<int64_t>(residuals.shape(0));
    const int64_t nd = static_cast<int64_t>(residuals.shape(1));
    const int64_t na = static_cast<int64_t>(active.shape(0));
    const int64_t nodes = static_cast<int64_t>(matchable.shape(0));
    if (nodes > nd) outside("decode_distinct_events: more matching nodes than detectors");
    const int64_t* r = residuals.data();
    const int64_t* act = active.data();
    const uint8_t* match = reinterpret_cast<const uint8_t*>(matchable.data());

    static const RowEvents row_events = row_events_kernel();
    // The events of each active row, counted first so that `events` has their exact size.
    int64_t total = 0, m = 0;
    for (int64_t i = 0; i < na; ++i) {
        if (act[i] < 0 || act[i] >= rows) outside("decode_distinct_events: a row outside residuals");
        const int64_t fired = row_events(r + act[i] * nd, match, nodes, nullptr, 0);
        total += fired;
        m += fired > 0;
    }

    const size_t kept_rows = static_cast<size_t>(m);
    sdim_native::RawArray<int64_t> kept(kept_rows), ptr(kept_rows + 1), rep(kept_rows);
    // The scalar fill writes an entry before it knows whether the node fired, never past `total`.
    sdim_native::RawArray<int64_t> events(static_cast<size_t>(total) + 1);
    std::vector<uint64_t> hashes(kept_rows);
    size_t size = 2;
    while (size < 2 * kept_rows) size *= 2;
    std::vector<int64_t> table(size, -1);

    int64_t e = 0;
    size_t k = 0;
    ptr[0] = 0;
    for (int64_t i = 0; i < na && k < kept_rows; ++i) {
        // At most `total - e`, which only rows changed by another thread could pass.
        const int64_t fired = row_events(r + act[i] * nd, match, nodes, events.data.get() + e, total - e);
        if (fired > 0) {
            e += fired;
            kept[k] = act[i];
            ptr[++k] = e;
        }
    }

    // FNV-1a of each row's events, then the first row with the same ones, by open addressing.
    for (size_t i = 0; i < k; ++i) {
        uint64_t h = 14695981039346656037ull;
        for (int64_t j = ptr[i]; j < ptr[i + 1]; ++j)
            h = (h ^ static_cast<uint64_t>(events[static_cast<size_t>(j)])) * 1099511628211ull;
        hashes[i] = (h ^ static_cast<uint64_t>(ptr[i + 1] - ptr[i])) * 1099511628211ull;
    }
    const uint64_t mask = size - 1;
    for (size_t i = 0; i < k; ++i) {
        size_t slot = static_cast<size_t>(hashes[i] & mask);
        const int64_t length = ptr[i + 1] - ptr[i];
        for (;;) {
            const int64_t first = table[slot];
            if (first < 0) {
                table[slot] = static_cast<int64_t>(i);
                rep[i] = static_cast<int64_t>(i);
                break;
            }
            const size_t f = static_cast<size_t>(first);
            if (hashes[f] == hashes[i] && ptr[f + 1] - ptr[f] == length &&
                std::equal(events.data.get() + ptr[i], events.data.get() + ptr[i + 1], events.data.get() + ptr[f])) {
                rep[i] = first;
                break;
            }
            slot = (slot + 1) & (size - 1);
        }
    }

    return nb::make_tuple(sdim_native::numpy_array(std::move(kept), k), sdim_native::numpy_array(std::move(ptr), k + 1),
                          sdim_native::numpy_array(std::move(events), static_cast<size_t>(e)),
                          sdim_native::numpy_array(std::move(rep), k));
}

// Python's % for d > 0.
inline int64_t mod(int64_t a, int64_t d) {
    const int64_t r = a % d;
    return r < 0 ? r + d : r;
}
// numba's int64 + - *, which wrap around.
inline int64_t wadd(int64_t a, int64_t b) {
    return static_cast<int64_t>(static_cast<uint64_t>(a) + static_cast<uint64_t>(b));
}
inline int64_t wsub(int64_t a, int64_t b) {
    return static_cast<int64_t>(static_cast<uint64_t>(a) - static_cast<uint64_t>(b));
}
inline int64_t wmul(int64_t a, int64_t b) {
    return static_cast<int64_t>(static_cast<uint64_t>(a) * static_cast<uint64_t>(b));
}

nb::tuple lift_pass(I64Out2 residuals, I64Out2 out, I64In1 shots, I64In2 pairs, I64In1 starts, I64In1 adj_start,
                    I64In1 adj_other, I64In1 adj_edge, I64In1 edge_u, I64In1 edge_v, I64In1 coef_u, I64In1 coef_v,
                    I64In1 inv_u, I64In1 inv_v, I64In2 obs, int64_t d, nb::object record, nb::object record_count) {
    const int64_t rows = static_cast<int64_t>(residuals.shape(0));
    const int64_t nd = static_cast<int64_t>(residuals.shape(1));
    const int64_t no = static_cast<int64_t>(out.shape(1));
    const int64_t ns = static_cast<int64_t>(shots.shape(0));
    const int64_t np = static_cast<int64_t>(pairs.shape(0));
    const int64_t na = static_cast<int64_t>(adj_other.shape(0));
    const int64_t m = static_cast<int64_t>(edge_u.shape(0));
    if (d <= 0 || static_cast<int64_t>(out.shape(0)) != rows || pairs.shape(1) != 2 ||
        static_cast<int64_t>(starts.shape(0)) != ns + 1 || static_cast<int64_t>(adj_start.shape(0)) < nd + 1 ||
        static_cast<int64_t>(adj_edge.shape(0)) != na || static_cast<int64_t>(edge_v.shape(0)) != m ||
        static_cast<int64_t>(coef_u.shape(0)) != m || static_cast<int64_t>(coef_v.shape(0)) != m ||
        static_cast<int64_t>(inv_u.shape(0)) != m || static_cast<int64_t>(inv_v.shape(0)) != m ||
        static_cast<int64_t>(obs.shape(0)) != m || static_cast<int64_t>(obs.shape(1)) != no)
        outside("decode_lift_pass: arrays of the wrong shape");

    int64_t* rec = nullptr;
    int64_t* rec_count = nullptr;
    int64_t rec_rows = 0;
    I64Out2 record_array;
    I64Out1 count_array;
    if (!record.is_none()) {
        record_array = nb::cast<I64Out2>(record, false);
        count_array = nb::cast<I64Out1>(record_count, false);
        if (record_array.shape(1) != 3 || count_array.shape(0) != 1)
            outside("decode_lift_pass: record arrays of the wrong shape");
        rec = record_array.data();
        rec_count = count_array.data();
        rec_rows = static_cast<int64_t>(record_array.shape(0));
    }

    const int64_t* sh = shots.data();
    const int64_t* pr = pairs.data();
    const int64_t* st = starts.data();
    const int64_t* a_start = adj_start.data();
    const int64_t* a_other = adj_other.data();
    const int64_t* a_edge = adj_edge.data();
    const int64_t* eu = edge_u.data();
    const int64_t* ev = edge_v.data();
    const int64_t* cu = coef_u.data();
    const int64_t* cv = coef_v.data();
    const int64_t* iu = inv_u.data();
    const int64_t* iv = inv_v.data();
    const int64_t* ob = obs.data();
    int64_t* res = residuals.data();
    int64_t* predicted = out.data();

    int64_t max_pairs = 0;
    for (int64_t i = 0; i < ns; ++i) {
        if (sh[i] < 0 || sh[i] >= rows || st[i] < 0 || st[i + 1] < st[i] || st[i + 1] > np)
            outside("decode_lift_pass: a shot or its pairs outside the arrays");
        max_pairs = std::max(max_pairs, st[i + 1] - st[i]);
    }
    const size_t n = static_cast<size_t>(nd), p = static_cast<size_t>(max_pairs);
    std::vector<int64_t> count(n, 0), xorred(n, 0), stamp(n, -1);
    std::vector<int64_t> edges(p), touched(2 * p), stack(2 * p);

    for (int64_t i = 0; i < ns; ++i) {
        const int64_t s = sh[i];
        const int64_t first = st[i];
        const int64_t n_pairs = st[i + 1] - first;
        for (int64_t j = 0; j < n_pairs; ++j) {
            int64_t a = pr[2 * (first + j)];
            int64_t b = pr[2 * (first + j) + 1];
            if (a < 0) std::swap(a, b);
            int64_t k = -1;
            if (0 <= a && a < nd) {
                if (0 <= b && b < nd && a_start[b + 1] - a_start[b] < a_start[a + 1] - a_start[a])
                    std::swap(a, b);  // search the shorter adjacency list
                const int64_t from = a_start[a], to = a_start[a + 1];
                if (from < to && (from < 0 || to > na)) outside("decode_lift_pass: adjacency past adj_other");
                for (int64_t t = from; t < to; ++t)
                    if (a_other[t] == b) {
                        k = a_edge[t];
                        break;
                    }
            }
            if (k < 0) return nb::make_tuple(kNoEdge, pr[2 * (first + j)], pr[2 * (first + j) + 1]);
            if (k >= m || eu[k] >= nd || ev[k] >= nd) outside("decode_lift_pass: an edge past the graph");
            edges[static_cast<size_t>(j)] = k;
        }
        size_t n_touched = 0;
        for (int64_t j = 0; j < n_pairs; ++j) {
            const int64_t k = edges[static_cast<size_t>(j)];
            for (const int64_t node : {eu[k], ev[k]}) {
                if (node < 0) continue;
                const size_t x = static_cast<size_t>(node);
                if (stamp[x] != i) {
                    stamp[x] = i;
                    count[x] = 0;
                    xorred[x] = 0;
                    touched[n_touched++] = node;
                }
                ++count[x];
                xorred[x] ^= j;
            }
        }
        size_t top = 0;
        for (size_t t = 0; t < n_touched; ++t)
            if (count[static_cast<size_t>(touched[t])] == 1) stack[top++] = touched[t];
        while (top > 0) {
            const int64_t node = stack[--top];
            const size_t x = static_cast<size_t>(node);
            if (count[x] != 1) continue;
            const int64_t j = xorred[x];
            count[x] = 0;
            xorred[x] = 0;
            const int64_t k = edges[static_cast<size_t>(j)];
            const int64_t u = eu[k], v = ev[k];
            const int64_t inv = node == u ? iu[k] : iv[k];
            if (inv == 0) return nb::make_tuple(kNotInvertible, k, node);
            const int64_t a = mod(wmul(res[s * nd + node], inv), d);
            if (a != 0) {
                if (u < 0) outside("decode_lift_pass: an edge past the graph");
                int64_t& at_u = res[s * nd + u];
                at_u = mod(wsub(at_u, wmul(a, cu[k])), d);
                if (v >= 0) {
                    int64_t& at_v = res[s * nd + v];
                    at_v = mod(wsub(at_v, wmul(a, cv[k])), d);
                }
                for (int64_t o = 0; o < no; ++o) {
                    int64_t& value = predicted[s * no + o];
                    value = mod(wadd(value, wmul(a, ob[k * no + o])), d);
                }
                if (rec != nullptr) {
                    const int64_t row = rec_count[0];
                    if (row < 0 || row >= rec_rows) outside("decode_lift_pass: record is full");
                    rec[3 * row] = s;
                    rec[3 * row + 1] = k;
                    rec[3 * row + 2] = a;
                    rec_count[0] = row + 1;
                }
            }
            const int64_t other = node == u ? v : u;
            if (other >= 0) {
                const size_t y = static_cast<size_t>(other);
                --count[y];
                xorred[y] ^= j;
                if (count[y] == 1) stack[top++] = other;
            }
        }
    }
    return nb::make_tuple(kOk, 0, 0);
}

}  // namespace

namespace sdim_native {

void bind_decode_lift(nb::module_& m) {
    m.def("decode_distinct_events", &distinct_events, "residuals"_a.noconvert(), "active"_a.noconvert(),
          "matchable"_a.noconvert(),
          "shepherd's _distinct_events, with the same results: (kept, ptr, events, rep).");
    m.def("decode_lift_pass", &lift_pass, "residuals"_a.noconvert(), "out"_a.noconvert(), "shots"_a.noconvert(),
          "pairs"_a.noconvert(), "starts"_a.noconvert(), "adj_start"_a.noconvert(), "adj_other"_a.noconvert(),
          "adj_edge"_a.noconvert(), "edge_u"_a.noconvert(), "edge_v"_a.noconvert(), "coef_u"_a.noconvert(),
          "coef_v"_a.noconvert(), "inv_u"_a.noconvert(), "inv_v"_a.noconvert(), "obs"_a.noconvert(), "d"_a,
          "record"_a = nb::none(), "record_count"_a = nb::none(),
          "shepherd's _lift_pass, with the same results and updates: (status, x, y).");
}

}  // namespace sdim_native
