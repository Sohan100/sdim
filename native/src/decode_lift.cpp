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
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <unordered_map>
#include <utility>
#include <vector>

#include "compile.hpp"
#include "cpu.hpp"
#include "decode_rows.hpp"
#include "numpy_out.hpp"
#include "unread_parts.hpp"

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

using F64In1 = nb::ndarray<const double, nb::ndim<1>, nb::c_contig, nb::device::cpu>;

template <typename T>
bool lift_aligned(const T* p) {
    return reinterpret_cast<uintptr_t>(p) % alignof(T) == 0;
}

// A lift asks PyMatching about whole event sets. It can omit a pass only if every
// event is in a component that cannot move an observable or raise a lift error.
nb::object lift_unread(BoolIn1 matchable, I64In1 u, I64In1 v, F64In1 weight, I64In1 inv_u, I64In1 inv_v, I64In2 obs) {
    const auto m = u.shape(0);
    const auto n = static_cast<int64_t>(matchable.shape(0));
    if (!m || n <= 0 || n >= (int64_t{1} << 31) || v.shape(0) != m || weight.shape(0) != m || inv_u.shape(0) != m ||
        inv_v.shape(0) != m || obs.shape(0) != m || !obs.shape(1) || !lift_aligned(u.data()) ||
        !lift_aligned(v.data()) || !lift_aligned(weight.data()) || !lift_aligned(inv_u.data()) ||
        !lift_aligned(inv_v.data()) || !lift_aligned(obs.data()))
        return nb::none();
    constexpr double maximum = 0x1p24 - 1;
    double low = maximum, high = 0;
    sdim_native::UnreadPartsBuilder parts(n);
    for (size_t i = 0; i < m; ++i) {
        const int64_t x = u.data()[i], y = v.data()[i];
        const double w = weight.data()[i];
        if (x < 0 || x >= n || y < -1 || y >= n || x == y || !(0 < w && w <= maximum)) return nb::none();
        low = std::min(low, w);
        high = std::max(high, w);
        bool keep = !inv_u.data()[i] || (y >= 0 && !inv_v.data()[i]);
        for (size_t j = 0; j < obs.shape(1) && !keep; ++j) keep = obs.data()[i * obs.shape(1) + j] != 0;
        parts.add(x, y, keep);
    }
    // Exclude any possible zero-weight tie introduced by integer scaling.
    if (low * maximum <= high) return nb::none();
    auto dropped = parts.finish();
    if (dropped.skip.empty()) return nb::none();
    return nb::bytes(dropped.skip.data(), dropped.skip.size());
}

const uint8_t* skip_bytes(nb::handle unread, size_t nodes) {
    if (unread.is_none()) return nullptr;
    if (!PyBytes_CheckExact(unread.ptr()) || static_cast<size_t>(PyBytes_GET_SIZE(unread.ptr())) != nodes)
        outside("match lift: wrong component mask");
    return reinterpret_cast<const uint8_t*>(PyBytes_AS_STRING(unread.ptr()));
}

bool unread_only(const uint8_t* skip, const int64_t* events, size_t count) {
    for (size_t i = 0; i < count; ++i)
        if (!skip[events[i]]) return false;
    return true;
}

nb::tuple distinct_events(I64In2 residuals, I64In1 active, BoolIn1 matchable, nb::object unread) {
    const int64_t rows = static_cast<int64_t>(residuals.shape(0));
    const int64_t nd = static_cast<int64_t>(residuals.shape(1));
    const int64_t na = static_cast<int64_t>(active.shape(0));
    const int64_t nodes = static_cast<int64_t>(matchable.shape(0));
    if (nodes > nd) outside("decode_distinct_events: more matching nodes than detectors");
    const int64_t* r = residuals.data();
    const int64_t* act = active.data();
    const uint8_t* match = reinterpret_cast<const uint8_t*>(matchable.data());

    const uint8_t* skip = skip_bytes(unread, matchable.shape(0));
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
            // A mixed row must reach PyMatching unchanged, including for tie decisions.
            if (skip && unread_only(skip, events.data.get() + e, static_cast<size_t>(fired))) continue;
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

// The matching graph and its edges' lines, as `_build_lift` makes them.
struct LiftGraph {
    I64In1 adj_start, adj_other, adj_edge, edge_u, edge_v, coef_u, coef_v, inv_u, inv_v;
    I64In2 obs;
    int64_t d;

    bool fits(int64_t nd, int64_t no) const {
        const auto m = edge_u.shape(0);
        return d > 0 && static_cast<int64_t>(adj_start.shape(0)) >= nd + 1 && adj_edge.shape(0) == adj_other.shape(0) &&
               edge_v.shape(0) == m && coef_u.shape(0) == m && coef_v.shape(0) == m && inv_u.shape(0) == m &&
               inv_v.shape(0) == m && obs.shape(0) == m && static_cast<int64_t>(obs.shape(1)) == no;
    }
};

struct LiftStatus {
    int64_t status = kOk, x = 0, y = 0;
};

// Peels the matching of one shot at a time.
class Peeler {
  public:
    Peeler(int64_t nd, size_t pairs)
        : count(static_cast<size_t>(nd), 0), xorred(static_cast<size_t>(nd), 0), stamp(static_cast<size_t>(nd), -1) {
        room(pairs);
    }

    void room(size_t pairs) {
        if (edges.size() >= pairs) return;
        edges.resize(pairs);
        touched.resize(2 * pairs);
        stack.resize(2 * pairs);
    }

    // The matched pairs pr[0 .. 2 * n_pairs) of a shot with the residuals res[0 .. nd) and the predictions
    // predicted[0 .. no), both updated.  peeled(edge, power) is called for each edge with a non-zero power.
    template <class F>
    LiftStatus shot(const LiftGraph& g, int64_t nd, int64_t no, const int64_t* pr, int64_t n_pairs, int64_t* res,
                    int64_t* predicted, F&& peeled) {
        const int64_t* a_start = g.adj_start.data();
        const int64_t* a_other = g.adj_other.data();
        const int64_t* a_edge = g.adj_edge.data();
        const int64_t* eu = g.edge_u.data();
        const int64_t* ev = g.edge_v.data();
        const int64_t* cu = g.coef_u.data();
        const int64_t* cv = g.coef_v.data();
        const int64_t* iu = g.inv_u.data();
        const int64_t* iv = g.inv_v.data();
        const int64_t* ob = g.obs.data();
        const int64_t na = static_cast<int64_t>(g.adj_other.shape(0));
        const int64_t m = static_cast<int64_t>(g.edge_u.shape(0));
        const int64_t d = g.d;
        n_touched = 0;
        for (int64_t j = 0; j < n_pairs; ++j) {
            int64_t a = pr[2 * j];
            int64_t b = pr[2 * j + 1];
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
            if (k < 0) return {kNoEdge, pr[2 * j], pr[2 * j + 1]};
            if (k >= m || eu[k] >= nd || ev[k] >= nd) outside("decode_lift_pass: an edge past the graph");
            edges[static_cast<size_t>(j)] = k;
        }
        ++shots;
        for (int64_t j = 0; j < n_pairs; ++j) {
            const int64_t k = edges[static_cast<size_t>(j)];
            for (const int64_t node : {eu[k], ev[k]}) {
                if (node < 0) continue;
                const size_t x = static_cast<size_t>(node);
                if (stamp[x] != shots) {
                    stamp[x] = shots;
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
            if (inv == 0) return {kNotInvertible, k, node};
            const int64_t a = mod(wmul(res[node], inv), d);
            if (a != 0) {
                if (u < 0) outside("decode_lift_pass: an edge past the graph");
                res[u] = mod(wsub(res[u], wmul(a, cu[k])), d);
                if (v >= 0) res[v] = mod(wsub(res[v], wmul(a, cv[k])), d);
                for (int64_t o = 0; o < no; ++o) predicted[o] = mod(wadd(predicted[o], wmul(a, ob[k * no + o])), d);
                peeled(k, a);
            }
            const int64_t other = node == u ? v : u;
            if (other >= 0) {
                const size_t y = static_cast<size_t>(other);
                --count[y];
                xorred[y] ^= j;
                if (count[y] == 1) stack[top++] = other;
            }
        }
        return {};
    }

    // The nodes of the last shot's matching.
    std::vector<int64_t> touched;
    size_t n_touched = 0;

  private:
    std::vector<int64_t> count, xorred, stamp, edges, stack;
    int64_t shots = 0;
};

nb::tuple lift_pass(I64Out2 residuals, I64Out2 out, I64In1 shots, I64In2 pairs, I64In1 starts, I64In1 adj_start,
                    I64In1 adj_other, I64In1 adj_edge, I64In1 edge_u, I64In1 edge_v, I64In1 coef_u, I64In1 coef_v,
                    I64In1 inv_u, I64In1 inv_v, I64In2 obs, int64_t d, nb::object record, nb::object record_count) {
    const int64_t rows = static_cast<int64_t>(residuals.shape(0));
    const int64_t nd = static_cast<int64_t>(residuals.shape(1));
    const int64_t no = static_cast<int64_t>(out.shape(1));
    const int64_t ns = static_cast<int64_t>(shots.shape(0));
    const int64_t np = static_cast<int64_t>(pairs.shape(0));
    const LiftGraph graph{adj_start, adj_other, adj_edge, edge_u, edge_v, coef_u, coef_v, inv_u, inv_v, obs, d};
    if (static_cast<int64_t>(out.shape(0)) != rows || pairs.shape(1) != 2 ||
        static_cast<int64_t>(starts.shape(0)) != ns + 1 || !graph.fits(nd, no))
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
    const int64_t* st = starts.data();
    int64_t max_pairs = 0;
    for (int64_t i = 0; i < ns; ++i) {
        if (sh[i] < 0 || sh[i] >= rows || st[i] < 0 || st[i + 1] < st[i] || st[i + 1] > np)
            outside("decode_lift_pass: a shot or its pairs outside the arrays");
        max_pairs = std::max(max_pairs, st[i + 1] - st[i]);
    }
    Peeler peeler(nd, static_cast<size_t>(max_pairs));
    for (int64_t i = 0; i < ns; ++i) {
        const int64_t s = sh[i];
        const LiftStatus found = peeler.shot(
            graph, nd, no, pairs.data() + 2 * st[i], st[i + 1] - st[i], residuals.data() + s * nd, out.data() + s * no,
            [&](int64_t k, int64_t a) {
                if (rec == nullptr) return;
                const int64_t row = rec_count[0];
                if (row < 0 || row >= rec_rows) outside("decode_lift_pass: record is full");
                rec[3 * row] = s;
                rec[3 * row + 1] = k;
                rec[3 * row + 2] = a;
                rec_count[0] = row + 1;
            });
        if (found.status != kOk) return nb::make_tuple(found.status, found.x, found.y);
    }
    return nb::make_tuple(kOk, 0, 0);
}

// `_match_and_lift` for a few shots in one call, from the caller's rows to the predictions.  `decode` is
// `_edges_call`'s function, called once per shot and pass.  None, with nothing done, for rows that Python
// must look at (see DetectorRows) and where the lift fails, whose error Python then raises.
#ifdef SDIM_LIFT_X86
// The large-q detector arrays use 32-bit entries. Read only nonzero
// lanes, in order, including values with a zero low byte.
template <typename V, class F>
SDIM_LIFT_TARGET("avx2")
void lift_residues_avx2(const V* row, int64_t nodes, int64_t q, F&& take) {
    static_assert(sizeof(V) == 4);
    const auto zero = _mm256_setzero_si256();
    int64_t t = 0;
    for (; t + 8 <= nodes; t += 8) {
        const auto v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(row + t));
        const auto off = _mm256_castsi256_ps(_mm256_cmpeq_epi32(v, zero));
        unsigned mask = ~static_cast<unsigned>(_mm256_movemask_ps(off)) & 255u;
        for (; mask; mask &= mask - 1) {
            const int64_t k = t + std::countr_zero(mask);
            const int64_t value = sdim_native::residue(row[k], q);
            if (value) take(k, value);
        }
    }
    for (; t < nodes; ++t) {
        const int64_t value = sdim_native::residue(row[t], q);
        if (value) take(t, value);
    }
}
#endif

class LiftRows {
  public:
    LiftRows(nb::object decode, BoolIn1 matchable, int64_t detectors, int64_t observables, I64In1 adj_start,
             I64In1 adj_other, I64In1 adj_edge, I64In1 edge_u, I64In1 edge_v, I64In1 coef_u, I64In1 coef_v, I64In1 inv_u,
             I64In1 inv_v, I64In2 obs, int64_t d, nb::object unread)
        : decode_(std::move(decode)), matchable_(matchable.data(), matchable.data() + matchable.shape(0)),
          detectors_(detectors), observables_(observables),
          graph_{adj_start, adj_other, adj_edge, edge_u, edge_v, coef_u, coef_v, inv_u, inv_v, obs, d} {
        if (detectors < static_cast<int64_t>(matchable_.size()) || observables < 1 || d < 2 ||
            !graph_.fits(detectors, observables))
            outside("LiftRows: arrays of the wrong shape");
        if (const auto* skip = skip_bytes(unread, matchable_.size())) skip_.assign(skip, skip + matchable_.size());
    }

    // Called only for an ordinary, unguarded matching graph. Keep the graph
    // unchanged if any edge may be omitted or become free after scaling.
    void uniform_edges(F64In1 weights) {
        const auto m = weights.shape(0);
        if (!m || m != graph_.edge_u.shape(0) || !lift_aligned(weights.data())) return;
        const double w = weights.data()[0];
        if (!(w > 0 && w <= 0x1p24 - 1) || !std::isfinite((0x1p24 - 1) / w)) return;
        for (size_t i = 1; i < m; ++i)
            if (weights.data()[i] != w) return;
        uniform_ = true;
    }

    // A short batch of literal zeros needs neither a graph traversal nor the arrays of a lift.
    // A nonzero multiple of q or an unusual layout is left to the ordinary solver.
    static nb::object quiet(nb::handle detections, int64_t detectors, int64_t observables) {
        const sdim_native::DetectorRows rows(detections.ptr(), detectors, 64);
        static constexpr uint8_t zero[8192] = {};
        if (!rows.ok || rows.contiguous_width() <= 0 || rows.bytes() > static_cast<int64_t>(sizeof zero) ||
            observables < 1 || observables > (int64_t{1} << 20) / rows.shots ||
            std::memcmp(rows.row(0), zero, static_cast<size_t>(rows.bytes())) != 0)
            return nb::none();
        auto& np = sdim_native::numpy_out_detail::numpy();
        void* data = nullptr;
        nb::object out = nb::steal(np.empty(np.i64, 2, static_cast<size_t>(rows.shots),
                                            static_cast<size_t>(observables), data));
        if (!out.is_valid()) throw nb::python_error();
        std::memset(data, 0, static_cast<size_t>(rows.shots * observables) * sizeof(int64_t));
        return out;
    }

    bool uniform() const { return uniform_; }
    bool direct_only() const { return decode_.is_none(); }

    nb::object decode(nb::handle detections, int64_t passes) {
        const sdim_native::DetectorRows rows(detections.ptr(), detectors_, uniform() ? (1 << 17) : sdim_native::kFewRows);
        if (!rows.ok) return nb::none();
        // Above 64 shots, leave busy batches to the general lift. Large graphs
        // can have more events yet still consist almost entirely of separated
        // pairs. Read before calling any matcher so a fallback never decodes twice.
        constexpr int group = 32;
        static_assert(sdim_native::kFewRows % group == 0);
        static constexpr uint8_t zero[4096] = {};
        size_t group_bytes = 0;
        if (rows.shots > 64 && uniform()) {
            constexpr int64_t sample = 32;
            // At a few percent of a large graph the forced pairs can still pay up to the
            // 64-event limit of the leaf scan. Keep the earlier cutoff on smaller graphs.
            const int64_t limit = std::max(std::clamp<int64_t>(detectors_ / 16, 12, 32),
                                           std::min<int64_t>(detectors_ / 32, 64));
            int64_t events = 0;
            for (int64_t s = 0; s < sample; ++s) {
                rows.read(s * rows.shots / sample, [&](const auto* row, bool boolean) {
                    sdim_native::nonzero_residues(row, boolean, detectors_, graph_.d,
                                                 [&](int64_t, int64_t) { ++events; });
                });
                if (events > limit * sample) return nb::none();
            }
            // At low noise whole groups of short rows are often empty. The
            // sample decides only whether to look, never whether to skip.
            const int64_t width = rows.contiguous_width();
            if (events <= 2 && width > 0 && width <= static_cast<int64_t>(sizeof zero) / group)
                group_bytes = static_cast<size_t>(group * width);
        }
#ifdef SDIM_LIFT_X86
        const auto isa = sdim_native::best_isa();
        const bool wide = detectors_ >= 64 && (isa == sdim_native::Isa::avx2 || isa == sdim_native::Isa::avx512);
#endif
        return solve(rows.shots, passes, [&](int64_t s, Work& work) {
            if (group_bytes && s % group == 0 && rows.shots - s >= group &&
                std::memcmp(rows.row(s), zero, group_bytes) == 0)
                return group;
            const auto take = [&](int64_t t, int64_t v) {
                work.residual[static_cast<size_t>(t)] = v;
                work.used.push_back(t);
            };
            rows.read(s, [&](const auto* row, bool boolean) {
#ifdef SDIM_LIFT_X86
                if constexpr (sizeof(*row) == 4) {
                    if (wide) return lift_residues_avx2(row, detectors_, graph_.d, take);
                }
#endif
                sdim_native::nonzero_residues(row, boolean, detectors_, graph_.d, take);
            });
            return 1;
        });
    }

    // The same lift for a loop's sparse rows. A long quiet interval between
    // events then costs no more than a short one. Check each range just before
    // reading it, as a Python call can separate two rows.
    nb::object sparse(I64In1 ptr, I64In1 det, I64In1 val, int64_t passes) {
        if (!lift_aligned(ptr.data()) || !lift_aligned(det.data()) || !lift_aligned(val.data()) ||
            !ptr.shape(0) || det.shape(0) != val.shape(0) || ptr(0) != 0 ||
            ptr(ptr.shape(0) - 1) != static_cast<int64_t>(det.shape(0)) || passes < 1)
            outside("LiftRows: invalid sparse rows");
        int64_t consumed = 0;
        return solve(static_cast<int64_t>(ptr.shape(0) - 1), passes, [&](int64_t s, Work& work) {
            const auto row = static_cast<size_t>(s);
            const auto begin = ptr(row), end = ptr(row + 1);
            if (begin != consumed || end < begin || end > static_cast<int64_t>(det.shape(0)) ||
                (row + 2 == ptr.shape(0) && end != static_cast<int64_t>(det.shape(0))))
                outside("LiftRows: invalid sparse offsets");
            consumed = end;
            int64_t previous = -1;
            for (auto i = static_cast<size_t>(begin); i < static_cast<size_t>(end); ++i) {
                const auto t = det(i);
                if (t <= previous || t >= detectors_) outside("LiftRows: invalid sparse detector");
                previous = t;
                const auto v = mod(val(i), graph_.d);
                if (v) {
                    work.residual[static_cast<size_t>(t)] = v;
                    work.used.push_back(t);
                }
            }
            return 1;
        });
    }

    template <class Read>
    nb::object solve(int64_t shots, int64_t passes, Read read) {
        auto& np = sdim_native::numpy_out_detail::numpy();
        const auto no = static_cast<size_t>(observables_);
        void* data = nullptr;
        nb::object out = nb::steal(np.empty(np.i64, 2, static_cast<size_t>(shots), no, data));
        if (!out.is_valid()) throw nb::python_error();
        auto* predicted = static_cast<int64_t*>(data);
        std::fill_n(predicted, static_cast<size_t>(shots) * no, int64_t{0});
        std::unique_ptr<Work> work = pool_.take();
        if (!work) work = std::make_unique<Work>(detectors_);
        Seen seen;
        bool active = false;
        for (int64_t s = 0; s < shots;) {
            // Up to eight detectors give at most 255 distinct nonempty event
            // sets. Their paths fit even if we keep them for the entire batch.
            if (s && s % sdim_native::kFewRows == 0) {
                if (PyErr_CheckSignals() != 0) throw nb::python_error();
                if (!uniform_ || detectors_ > 8) seen.clear();
            }
            work->used.clear();
            auto* row = predicted;
            const int n = read(s, *work);
            s += n;
            predicted += static_cast<size_t>(n) * no;
            if (work->used.empty()) continue;
            active = true;
            // An exception leaves residuals behind, so it drops the work arrays with them.
            const bool done = lift(*work, shots > 1 ? &seen : nullptr, passes, row);
            for (const int64_t t : work->used) work->residual[static_cast<size_t>(t)] = 0;
            if (!done) {
                pool_.give_back(std::move(work));
                return nb::none();
            }
        }
        pool_.give_back(std::move(work));
        // Charge a first call with events against the same budget as the sparse shortcut.
        if (direct_only()) return nb::make_tuple(out, active);
        return out;
    }

    // For Python's garbage collector: `decode` may be part of a cycle.
    static int traverse(PyObject* self, visitproc visit, void* arg) {
        Py_VISIT(Py_TYPE(self));
        if (nb::inst_ready(self)) {
            nb::handle decode = nb::inst_ptr<LiftRows>(self)->decode_;
            Py_VISIT(decode.ptr());
        }
        return 0;
    }
    static int clear(PyObject* self) {
        if (nb::inst_ready(self)) nb::inst_ptr<LiftRows>(self)->decode_.reset();
        return 0;
    }

  private:
    struct Work {
        explicit Work(int64_t nd) : residual(static_cast<size_t>(nd), 0), peeler(nd, 16) {}
        std::vector<int64_t> residual;    // zeros between shots
        std::vector<int64_t> used;        // the detectors whose residual may be non-zero
        std::vector<int64_t> events, pairs, direct;
        Peeler peeler;
    };

    // The matchings of a call by their events, None where PyMatching refuses them.
    struct EventsHash {
        size_t operator()(const std::vector<int64_t>& events) const {
            uint64_t h = 14695981039346656037ull;
            for (const int64_t t : events) h = (h ^ static_cast<uint64_t>(t)) * 1099511628211ull;
            return static_cast<size_t>(h ^ (h >> 32));
        }
    };
    using Seen = std::unordered_map<std::vector<int64_t>, nb::object, EventsHash>;

    // With equal positive weights, each path costs at least one edge per
    // fired endpoint, except a direct pair saves one edge. A disjoint union
    // of pairs and isolated boundary neighbours attains this lower bound.
    // Every pair is forced. Two isolated events can still tie by going
    // through one common neighbour instead of taking their boundary edges.
    // Rule that out before accepting more than one boundary edge.
    bool separate(const Work& work, int64_t x, int64_t a, int64_t b) const {
        if (b - a > 16) return false;
        for (size_t i = 1; i < work.pairs.size(); i += 2) {
            if (work.pairs[i] != -1) continue;
            const int64_t y = work.pairs[i - 1];
            const int64_t lo = graph_.adj_start.data()[y], hi = graph_.adj_start.data()[y + 1];
            if (hi - lo > 16 || y == x) return false;
            for (int64_t k = a; k < b; ++k) {
                const int64_t z = graph_.adj_other.data()[k];
                if (z < 0) continue;
                for (int64_t t = lo; t < hi; ++t)
                    if (graph_.adj_other.data()[t] == z) return false;
            }
        }
        return true;
    }

    // The fired subgraph can have more edges than the answer, for example
    // four consecutive events in a chain. To attain the same lower bound,
    // every non-isolated event must still have a direct partner. Eliminate
    // leaves only if this proves a unique perfect matching of all of them.
    bool forced_pairs(Work& work) const {
        const size_t n = work.events.size();
        if (n > 64) return false;
        work.pairs.clear();
        uint64_t neighbours[64] = {};
        uint64_t active = 0;
        size_t singles = 0;
        const auto first = work.events.begin(), last = work.events.end();
        for (size_t i = 0; i < n; ++i) {
            const int64_t x = work.events[i];
            const int64_t a = graph_.adj_start.data()[x], b = graph_.adj_start.data()[x + 1];
            if (a < 0 || b <= a || static_cast<size_t>(b) > graph_.adj_other.shape(0)) return false;
            bool boundary = false;
            for (int64_t t = a; t < b; ++t) {
                const int64_t y = graph_.adj_other.data()[t];
                if (y == -1) {
                    if (boundary) return false;
                    boundary = true;
                    continue;
                }
                if (y < 0 || y == x || static_cast<size_t>(y) >= matchable_.size()) return false;
                if (!matchable_[y] || !work.residual[y]) continue;
                const auto at = std::lower_bound(first, last, y);
                if (at == last || *at != y) return false;
                const auto bit = uint64_t{1} << (at - first);
                if (neighbours[i] & bit) return false;
                neighbours[i] |= bit;
            }
            if (neighbours[i]) {
                active |= uint64_t{1} << i;
            } else {
                if (!boundary || singles >= 8 || (singles && !separate(work, x, a, b))) return false;
                ++singles;
                work.pairs.push_back(x);
                work.pairs.push_back(-1);
            }
        }
        while (active) {
            uint64_t left = active;
            while (left) {
                const int i = std::countr_zero(left);
                const uint64_t to = neighbours[i] & active;
                if (!to) return false;
                if (std::has_single_bit(to)) {
                    const int j = std::countr_zero(to);
                    const uint64_t from = uint64_t{1} << i;
                    if (!(neighbours[j] & from)) return false;
                    work.pairs.push_back(work.events[std::min(i, j)]);
                    work.pairs.push_back(work.events[std::max(i, j)]);
                    active &= ~(to | from);
                    break;
                }
                left &= left - 1;
            }
            if (!left) return false;   // no forced edge, keep PyMatching's choice
        }
        return true;
    }

    bool direct_pairs(Work& work) const {
        work.pairs.clear();
        work.direct.clear();
        size_t singles = 0;
        for (const int64_t x : work.events) {
            const int64_t a = graph_.adj_start.data()[x], b = graph_.adj_start.data()[x + 1];
            if (a < 0 || b <= a || static_cast<size_t>(b) > graph_.adj_other.shape(0)) return false;
            int64_t y = -1, edge = -1;
            bool boundary = false;
            for (int64_t k = a; k < b; ++k) {
                const int64_t z = graph_.adj_other.data()[k];
                if (z == -1) {
                    if (boundary) return false;
                    boundary = true;
                    if (y == -1) edge = graph_.adj_edge.data()[k];
                } else {
                    if (z < 0 || z == x || static_cast<size_t>(z) >= matchable_.size()) return false;
                    if (!matchable_[z] || !work.residual[z]) continue;
                    if (y != -1) {
                        work.direct.clear();
                        return forced_pairs(work);
                    }
                    y = z;
                    edge = graph_.adj_edge.data()[k];
                }
            }
            if (y == -1) {
                if (!boundary || singles >= 8 || (singles && !separate(work, x, a, b))) return false;
                ++singles;
            } else if (x > y) {
                continue;
            }
            work.direct.push_back(edge);
            work.pairs.push_back(x);
            work.pairs.push_back(y);
        }
        return work.pairs.size() == work.events.size() + singles;
    }

    // For disjoint one-edge components the peeler pops v first, or u
    // if v is the boundary. All endpoints already belong to work.used.
    bool peel_pairs(Work& work, int64_t* predicted) const {
        const int64_t d = graph_.d;
        for (size_t i = 0; i < work.direct.size(); ++i) {
            const size_t e = static_cast<size_t>(work.direct[i]);
            if (e >= graph_.edge_u.shape(0)) return false;
            const auto u = graph_.edge_u.data()[e], v = graph_.edge_v.data()[e];
            const auto x = work.pairs[2 * i], y = work.pairs[2 * i + 1];
            if (u < 0 || !((u == x && v == y) || (u == y && v == x))) return false;
            const int64_t inv = v < 0 ? graph_.inv_u.data()[e] : graph_.inv_v.data()[e];
            if (!inv) return false;
            const int64_t charge = work.residual[v < 0 ? u : v];
            const int64_t a = inv == 1 ? charge : inv == d - 1 ? d - charge : mod(wmul(charge, inv), d);
            const auto subtract = [d, a](int64_t r, int64_t c) {
                if (c == 1) return r >= a ? r - a : r + (d - a);
                if (c == d - 1) return r >= d - a ? r - (d - a) : r + a;
                return mod(wsub(r, wmul(a, c)), d);
            };
            work.residual[u] = subtract(work.residual[u], graph_.coef_u.data()[e]);
            if (v >= 0) work.residual[v] = subtract(work.residual[v], graph_.coef_v.data()[e]);
            const auto* obs = graph_.obs.data() + e * static_cast<size_t>(observables_);
            for (int64_t j = 0; j < observables_; ++j)
                if (obs[j]) predicted[j] = mod(wadd(predicted[j], wmul(a, obs[j])), d);
        }
        return true;
    }

    bool lift(Work& work, Seen* seen, int64_t passes, int64_t* predicted) const {
        auto& np = sdim_native::numpy_out_detail::numpy();
        const auto nodes = static_cast<int64_t>(matchable_.size());
        for (int64_t pass = 0; pass < passes; ++pass) {
            work.events.clear();
            for (const int64_t t : work.used)
                if (t < nodes && matchable_[static_cast<size_t>(t)] != 0 && work.residual[static_cast<size_t>(t)] != 0)
                    work.events.push_back(t);
            if (work.events.empty()) return true;
            if (!skip_.empty() && unread_only(skip_.data(), work.events.data(), work.events.size())) return true;
            if (pass > 0) {
                std::sort(work.events.begin(), work.events.end());
                work.events.erase(std::unique(work.events.begin(), work.events.end()), work.events.end());
            }
            nb::object found;
            I64In2 pairs;
            const int64_t* ends;
            size_t count;
            // Test the complete event set, including every unread component.
            // An unresolved row reaches PyMatching with no event removed.
            if (uniform_ && direct_pairs(work)) {
                if (!work.direct.empty() && graph_.d <= INT32_MAX) {
                    if (!peel_pairs(work, predicted)) return false;
                    continue;
                }
                ends = work.pairs.data();
                count = work.pairs.size() / 2;
            } else {
                // With no matching graph yet, decline the whole batch at
                // the first tie. The caller has seen none of the predictions.
                if (direct_only()) return false;
                void* data = nullptr;
                // PyMatching is deterministic, so equal events are matched once.
                nb::object* known = seen == nullptr ? nullptr : &(*seen)[work.events];
                if (known != nullptr && known->is_valid()) {
                    found = *known;
                } else {
                    nb::object events = nb::steal(np.empty(np.i64, 1, work.events.size(), 0, data));
                    if (!events.is_valid()) throw nb::python_error();
                    std::copy(work.events.begin(), work.events.end(), static_cast<int64_t*>(data));
                    found = nb::steal(PyObject_CallOneArg(decode_.ptr(), events.ptr()));
                    if (!found.is_valid()) {
                        // Odd parity in a component without a boundary.
                        if (!PyErr_ExceptionMatches(PyExc_ValueError)) throw nb::python_error();
                        PyErr_Clear();
                        found = nb::none();
                    }
                    if (known != nullptr) *known = found;
                }
                if (found.is_none()) return true;    // the shot stops here
                if (!nb::try_cast(found, pairs, false) || pairs.shape(1) != 2) return false;
                ends = pairs.data();
                count = pairs.shape(0);
            }
            work.peeler.room(count);
            const LiftStatus status =
                work.peeler.shot(graph_, detectors_, observables_, ends, static_cast<int64_t>(count),
                                 work.residual.data(), predicted, [](int64_t, int64_t) {});
            work.used.insert(work.used.end(), work.peeler.touched.begin(),
                             work.peeler.touched.begin() + static_cast<std::ptrdiff_t>(work.peeler.n_touched));
            if (status.status != kOk) return false;
        }
        return true;
    }

    nb::object decode_;
    std::vector<uint8_t> matchable_, skip_;
    bool uniform_ = false;
    int64_t detectors_, observables_;
    LiftGraph graph_;
    sdim_native::WorkPool<Work> pool_;
};

}  // namespace

namespace sdim_native {

void bind_decode_lift(nb::module_& m) {
    static PyType_Slot slots[] = {{Py_tp_traverse, reinterpret_cast<void*>(&LiftRows::traverse)},
                                  {Py_tp_clear, reinterpret_cast<void*>(&LiftRows::clear)},
                                  {0, nullptr}};
    nb::class_<LiftRows>(m, "LiftRows", nb::type_slots(slots))
        .def(nb::init<nb::object, BoolIn1, int64_t, int64_t, I64In1, I64In1, I64In1, I64In1, I64In1, I64In1, I64In1,
                      I64In1, I64In1, I64In2, int64_t, nb::object>(),
             "decode"_a.none(), "matchable"_a.noconvert(), "num_detectors"_a, "num_observables"_a, "adj_start"_a.noconvert(),
             "adj_other"_a.noconvert(), "adj_edge"_a.noconvert(), "edge_u"_a.noconvert(), "edge_v"_a.noconvert(),
             "coef_u"_a.noconvert(), "coef_v"_a.noconvert(), "inv_u"_a.noconvert(), "inv_v"_a.noconvert(),
             "obs"_a.noconvert(), "d"_a, "unread"_a = nb::none())
        .def_static("_quiet", &LiftRows::quiet, "detections"_a, "num_detectors"_a, "num_observables"_a)
        .def_prop_ro("_uniform", &LiftRows::uniform)
        .def_prop_ro("_direct_only", &LiftRows::direct_only)
        .def("_uniform_edges", &LiftRows::uniform_edges, "weight"_a.noconvert())
        .def("_sparse", &LiftRows::sparse, "ptr"_a.noconvert(), "det"_a.noconvert(), "val"_a.noconvert(), "passes"_a)
        .def("__call__", &LiftRows::decode, "detections"_a.none(), "passes"_a,
             "The predictions of a few shots from their dense detector values, or None when Python must decode them.");
    m.def("match_lift_unread", &lift_unread, "matchable"_a.noconvert(), "edge_u"_a.noconvert(),
          "edge_v"_a.noconvert(), "weight"_a.noconvert(), "inv_u"_a.noconvert(), "inv_v"_a.noconvert(),
          "obs"_a.noconvert(), "The lift's optional mask of components that cannot affect predictions.");
    m.def("decode_distinct_events", &distinct_events, "residuals"_a.noconvert(), "active"_a.noconvert(),
          "matchable"_a.noconvert(), "unread"_a = nb::none(),
          "shepherd's _distinct_events, with the same results: (kept, ptr, events, rep).");
    m.def("decode_lift_pass", &lift_pass, "residuals"_a.noconvert(), "out"_a.noconvert(), "shots"_a.noconvert(),
          "pairs"_a.noconvert(), "starts"_a.noconvert(), "adj_start"_a.noconvert(), "adj_other"_a.noconvert(),
          "adj_edge"_a.noconvert(), "edge_u"_a.noconvert(), "edge_v"_a.noconvert(), "coef_u"_a.noconvert(),
          "coef_v"_a.noconvert(), "inv_u"_a.noconvert(), "inv_v"_a.noconvert(), "obs"_a.noconvert(), "d"_a,
          "record"_a = nb::none(), "record_count"_a = nb::none(),
          "shepherd's _lift_pass, with the same results and updates: (status, x, y).");
}

}  // namespace sdim_native
