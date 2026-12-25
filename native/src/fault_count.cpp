// The kernels of sdim.fault_count and sdim.dem._replay_fired, so their first call needs no numba. Each
// is its numba kernel step for step: the same binary64 operations in the same order (this file is
// compiled with -ffp-contract=off) and the same draws from the same xoshiro256** states. The skips use
// the logarithm of sdim._geometric (geo_skip.hpp), whose tables Python hands over once
// (`fault_count_tables`).
#include "fault_count.hpp"

#include "geo_skip.hpp"
#include "numpy_out.hpp"
#include "lengths.hpp"

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>

#include <algorithm>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <type_traits>
#include <vector>

namespace nb = nanobind;
using namespace nb::literals;

namespace sdim_native {
namespace {

template <class T>
using In = nb::ndarray<const T, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
template <class T>
using Out = nb::ndarray<T, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
using States = nb::ndarray<const uint64_t, nb::ndim<2>, nb::c_contig, nb::device::cpu>;
using Table = nb::ndarray<const double, nb::ndim<2>, nb::c_contig, nb::device::cpu>;
using Info = nb::ndarray<const int64_t, nb::ndim<2>, nb::c_contig, nb::device::cpu>;
using Rows = nb::ndarray<nb::ndim<2>, nb::c_contig, nb::device::cpu>;

sdim_geo::Tables g_tables;
std::atomic<bool> g_tables_set{false};

constexpr uint64_t kLow32 = 0xFFFFFFFFu;
constexpr int64_t kInsertionSortMax = 24;      // sdim.fault_count._INSERTION_SORT_MAX
constexpr double kPmfFloor = 1e-300;           // sdim.fault_count._PMF_FLOOR

struct Rng {
    uint64_t s0, s1, s2, s3;
    explicit Rng(const uint64_t* s) : s0(s[0]), s1(s[1]), s2(s[2]), s3(s[3]) {}
    inline uint64_t next() {
        const uint64_t result = std::rotl(s1 * 5, 7) * 9;
        const uint64_t t = s1 << 17;
        s2 ^= s0;
        s3 ^= s1;
        s1 ^= s2;
        s0 ^= s3;
        s2 ^= t;
        s3 = std::rotl(s3, 45);
        return result;
    }
};

// sdim.dem._open_unit.
inline double open_unit(uint64_t r) { return (static_cast<double>(r >> 11) + 0.5) * (1.0 / 9007199254740992.0); }

// sdim._geometric._skip_unit.
inline double skip_unit(double u, double lk, int64_t limit) {
    const auto n = static_cast<uint64_t>(u * 18014398509481984.0);
    const double inv = 1.0 / lk;
    const double x = sdim_geo::ln_fast(g_tables, n) * inv;
    const double delta = (x + std::fabs(inv)) * sdim_geo::kMargin;
    if (x - delta >= static_cast<double>(limit)) return x;
    const double f = std::floor(x);
    if (x - f > delta && (f + 1.0) - x > delta) return f;
    return sdim_geo::skip_exact(g_tables, n, lk);
}

// ------------------------------------------------------------------ the law of K

nb::tuple group_pmfs(In<int64_t> group_n, In<double> p, In<double> odds) {
    require(len_of(p) == len_of(group_n), "group_pmfs: p has the wrong length");
    require(len_of(odds) == len_of(group_n), "group_pmfs: odds has the wrong length");
    const auto n_groups = static_cast<int64_t>(group_n.shape(0));
    std::vector<int64_t> win_lo(n_groups), win_hi(n_groups), mode(n_groups), ptr(n_groups + 1);
    std::vector<double> pmf;
    {
        nb::gil_scoped_release release;
        for (int64_t g = 0; g < n_groups; ++g) {
            const int64_t n = group_n.data()[g];
            const double o = odds.data()[g];
            auto m = static_cast<int64_t>(std::floor((static_cast<double>(n) + 1.0) * p.data()[g]));
            m = std::min(std::max<int64_t>(m, 0), n);
            int64_t hi = m;
            double term = 1.0;
            while (hi < n) {
                term *= static_cast<double>(n - hi) / (static_cast<double>(hi) + 1.0) * o;
                if (!(term >= kPmfFloor)) break;
                ++hi;
            }
            int64_t lo = m;
            term = 1.0;
            while (lo > 0) {
                term *= static_cast<double>(lo) / ((static_cast<double>(n - lo) + 1.0) * o);
                if (!(term >= kPmfFloor)) break;
                --lo;
            }
            mode[g] = m;
            win_lo[g] = lo;
            win_hi[g] = hi;
            ptr[g + 1] = ptr[g] + (hi - lo + 1);
        }
        pmf.resize(static_cast<size_t>(ptr[n_groups]));
        for (int64_t g = 0; g < n_groups; ++g) {
            const int64_t n = group_n.data()[g];
            const double o = odds.data()[g];
            double* const base = pmf.data() + (ptr[g] - win_lo[g]);
            const int64_t m = mode[g];
            base[m] = 1.0;
            double total = 1.0, term = 1.0;
            for (int64_t c = m; c < win_hi[g]; ++c) {
                term *= static_cast<double>(n - c) / (static_cast<double>(c) + 1.0) * o;
                base[c + 1] = term;
                total += term;
            }
            term = 1.0;
            for (int64_t c = m; c > win_lo[g]; --c) {
                term *= static_cast<double>(c) / ((static_cast<double>(n - c) + 1.0) * o);
                base[c - 1] = term;
                total += term;
            }
            for (int64_t c = win_lo[g]; c <= win_hi[g]; ++c) base[c] /= total;
        }
    }
    return nb::make_tuple(numpy_array(std::move(win_lo)), numpy_array(std::move(ptr)), numpy_array(std::move(pmf)),
                          numpy_array(std::move(mode)));
}

nb::tuple convolve_groups(In<int64_t> win_lo, In<int64_t> ptr, In<double> pmf, int64_t kmax, bool keep_rows) {
    const auto n_groups = static_cast<int64_t>(win_lo.shape(0));
    if (kmax < 0 || kmax >= (int64_t{1} << 40)) throw nb::value_error("kmax out of range");
    require(len_of(ptr) == n_groups + 1, "convolve_groups: ptr has the wrong length");
    require(len_of(pmf) >= ptr.data()[n_groups], "convolve_groups: pmf has the wrong length");
    const auto columns = static_cast<size_t>(kmax) + 1;
    const size_t kept = keep_rows ? static_cast<size_t>(n_groups) : 0;
    std::vector<double> table(kept * columns), cur(columns), next(columns), suffix;
    double above = 0.0;
    {
        nb::gil_scoped_release release;
        cur[0] = 1.0;
        int64_t a_lo = 0, a_hi = 0, widest = 0;
        for (int64_t g = 0; g < n_groups; ++g) widest = std::max(widest, ptr.data()[g + 1] - ptr.data()[g]);
        suffix.assign(static_cast<size_t>(widest) + 1, 0.0);
        for (int64_t g = 0; g < n_groups; ++g) {
            const int64_t lo = win_lo.data()[g], base = ptr.data()[g], w = ptr.data()[g + 1] - base;
            const double* const row = pmf.data() + base;
            suffix[w] = 0.0;
            for (int64_t m = w - 1; m >= 0; --m) suffix[m] = suffix[m + 1] + row[m];
            std::fill(next.begin(), next.end(), 0.0);
            for (int64_t i = a_lo; i <= a_hi; ++i) {
                const double x = cur[i];
                if (x == 0.0) continue;
                const int64_t m_end = std::min(w, std::max<int64_t>(kmax - i - lo + 1, 0));
                for (int64_t m = 0; m < m_end; ++m) next[i + lo + m] += x * row[m];
                if (m_end < w) above += x * suffix[m_end];
            }
            int64_t n_lo = a_lo + lo;
            int64_t n_hi = std::min(kmax, a_hi + lo + w - 1);
            while (n_lo <= n_hi && next[n_lo] == 0.0) ++n_lo;
            while (n_hi >= n_lo && next[n_hi] == 0.0) --n_hi;
            a_lo = n_lo;
            a_hi = n_hi;
            cur.swap(next);
            if (keep_rows) std::copy(cur.begin(), cur.end(), table.begin() + static_cast<std::ptrdiff_t>(g) * columns);
        }
    }
    return nb::make_tuple(numpy_array(std::move(table), kept, columns), numpy_array(std::move(cur)), above);
}

nb::tuple alias_table(In<double> q) {
    const auto n = static_cast<int64_t>(q.shape(0));
    std::vector<double> accept(n), scaled(n);
    std::vector<int64_t> alias(n), small(n), large(n);
    {
        nb::gil_scoped_release release;
        int64_t n_small = 0, n_large = 0;
        for (int64_t i = 0; i < n; ++i) {
            alias[i] = i;
            scaled[i] = q.data()[i] * static_cast<double>(n);
        }
        for (int64_t i = 0; i < n; ++i) {
            if (scaled[i] < 1.0) small[n_small++] = i;
            else large[n_large++] = i;
        }
        while (n_small > 0 && n_large > 0) {
            const int64_t s = small[--n_small];
            const int64_t g = large[n_large - 1];
            accept[s] = scaled[s];
            alias[s] = g;
            scaled[g] = (scaled[g] + scaled[s]) - 1.0;
            if (scaled[g] < 1.0) {
                --n_large;
                small[n_small++] = g;
            }
        }
        for (int64_t j = 0; j < n_large; ++j) accept[large[j]] = 1.0;
        for (int64_t j = 0; j < n_small; ++j) accept[small[j]] = 1.0;
    }
    return nb::make_tuple(numpy_array(std::move(accept)), numpy_array(std::move(alias)));
}

// ------------------------------------------------------------------ choosing the fired mechanisms

// The k chosen mechanisms of a shot in increasing order, merged with the always-on ones into `row`.
void merge_chosen(std::vector<int64_t>& buf, const int64_t* always, int64_t n_always, int64_t* row) {
    const auto k = static_cast<int64_t>(buf.size());
    if (k <= kInsertionSortMax) {
        for (int64_t j = 1; j < k; ++j) {
            const int64_t x = buf[j];
            int64_t m = j - 1;
            while (m >= 0 && buf[m] > x) {
                buf[m + 1] = buf[m];
                --m;
            }
            buf[m + 1] = x;
        }
    } else {
        std::sort(buf.begin(), buf.end());
    }
    int64_t ia = 0, ib = 0;
    for (int64_t j = 0; j < k + n_always; ++j) {
        if (ib >= k || (ia < n_always && always[ia] < buf[ib])) row[j] = always[ia++];
        else row[j] = buf[ib++];
    }
}

void check_blocks(int64_t c_lo, int64_t c_hi, int64_t shots, int64_t chunk, const States& states, int64_t k,
                  int64_t per, size_t room) {
    if (c_lo < 0 || c_hi < c_lo || chunk <= 0 || k < 0 || states.shape(1) != 4
        || static_cast<size_t>(c_hi) > states.shape(0))
        throw nb::value_error("fault_count: blocks out of range");
    const int64_t last = std::min(shots, c_hi * chunk);
    const int64_t rows = std::max<int64_t>(last - c_lo * chunk, 0);
    if (per && static_cast<size_t>(rows) > room / static_cast<size_t>(per))
        throw nb::value_error("fault_count: the output is too small");
}

int64_t select_by_rejection(int64_t c_lo, int64_t c_hi, int64_t shots, int64_t chunk, States states, int64_t k,
                            In<double> accept, In<int64_t> alias, uint64_t thresh, In<int64_t> counted,
                            In<int64_t> always, int64_t max_tries, Out<int64_t> mark, Out<int64_t> epoch,
                            Out<int64_t> out) {
    const auto n_always = static_cast<int64_t>(always.shape(0));
    const int64_t per = k + n_always;
    check_blocks(c_lo, c_hi, shots, chunk, states, k, per, out.shape(0));
    const auto n_u = static_cast<uint64_t>(accept.shape(0));
    require(len_of(alias) == len_of(accept), "select_by_rejection: alias has the wrong length");
    require(len_of(counted) >= len_of(accept), "select_by_rejection: counted has the wrong length");
    require(k == 0 || len_of(accept) > 0, "select_by_rejection: accept has the wrong length");
    require(len_of(mark) >= len_of(accept), "select_by_rejection: mark has the wrong length");
    require(len_of(epoch) >= 1, "select_by_rejection: epoch has the wrong length");
    nb::gil_scoped_release release;
    int64_t stamp = epoch.data()[0];
    int64_t* const marks = mark.data();
    std::vector<int64_t> buf(static_cast<size_t>(k));
    for (int64_t c = c_lo; c < c_hi; ++c) {
        Rng rng(states.data() + 4 * c);
        const int64_t n_shots = std::min(chunk, shots - c * chunk);
        int64_t row = (c - c_lo) * chunk * per;
        for (int64_t shot = 0; shot < n_shots; ++shot) {
            int64_t tries = 0;
            while (true) {
                if (++tries > max_tries) {
                    epoch.data()[0] = stamp;
                    return c;
                }
                ++stamp;
                bool distinct = true;
                for (int64_t j = 0; j < k; ++j) {
                    uint64_t prod;
                    do {
                        prod = (rng.next() >> 32) * n_u;
                    } while ((prod & kLow32) < thresh);
                    auto i = static_cast<int64_t>(prod >> 32);
                    const uint64_t r = rng.next();
                    if (!(open_unit(r) < accept.data()[i])) i = alias.data()[i];
                    if (marks[i] == stamp) {
                        distinct = false;
                        break;
                    }
                    marks[i] = stamp;
                    buf[j] = counted.data()[i];
                }
                if (distinct) break;
            }
            merge_chosen(buf, always.data(), n_always, out.data() + row);
            row += per;
        }
    }
    epoch.data()[0] = stamp;
    return -1;
}

int64_t select_by_groups(int64_t c_lo, int64_t c_hi, int64_t shots, int64_t chunk, States states, int64_t k,
                         In<int64_t> group_n, In<int64_t> group_start, In<int64_t> cum_n, In<int64_t> members,
                         In<int64_t> win_lo, In<int64_t> ptr, In<double> pmf, In<int64_t> mode, Table table,
                         In<int64_t> always, Out<int64_t> mark, Out<int64_t> epoch, Out<int64_t> out) {
    const auto n_groups = static_cast<int64_t>(group_n.shape(0));
    const auto n_always = static_cast<int64_t>(always.shape(0));
    const int64_t per = k + n_always;
    check_blocks(c_lo, c_hi, shots, chunk, states, k, per, out.shape(0));
    if (static_cast<int64_t>(table.shape(0)) != n_groups || static_cast<int64_t>(table.shape(1)) <= k)
        throw nb::value_error("fault_count: a group table of the wrong shape");
    const auto columns = static_cast<int64_t>(table.shape(1));
    require(len_of(group_start) == n_groups, "select_by_groups: group_start has the wrong length");
    require(len_of(cum_n) == n_groups, "select_by_groups: cum_n has the wrong length");
    require(len_of(win_lo) == n_groups, "select_by_groups: win_lo has the wrong length");
    require(len_of(mode) == n_groups, "select_by_groups: mode has the wrong length");
    require(len_of(ptr) == n_groups + 1, "select_by_groups: ptr has the wrong length");
    require(len_of(pmf) >= ptr.data()[n_groups], "select_by_groups: pmf has the wrong length");
    require(n_groups == 0 || len_of(members) >= cum_n.data()[n_groups - 1],
            "select_by_groups: members has the wrong length");
    require(len_of(mark) >= len_of(members), "select_by_groups: mark has the wrong length");
    require(len_of(epoch) >= 1, "select_by_groups: epoch has the wrong length");
    nb::gil_scoped_release release;
    int64_t stamp = epoch.data()[0];
    int64_t* const marks = mark.data();
    std::vector<int64_t> buf(static_cast<size_t>(k));
    for (int64_t c = c_lo; c < c_hi; ++c) {
        Rng rng(states.data() + 4 * c);
        const int64_t n_shots = std::min(chunk, shots - c * chunk);
        int64_t row = (c - c_lo) * chunk * per;
        for (int64_t shot = 0; shot < n_shots; ++shot) {
            ++stamp;
            int64_t j = k, pos = 0;
            for (int64_t g = n_groups - 1; g >= 0; --g) {
                const int64_t n_g = group_n.data()[g];
                int64_t count = j;
                if (g != 0) {
                    const int64_t before = cum_n.data()[g - 1];
                    const int64_t c_min = j > before ? j - before : 0;
                    const int64_t c_max = n_g < j ? n_g : j;
                    count = -1;
                    if (c_min == c_max) {
                        count = c_min;
                    } else {
                        const int64_t base = ptr.data()[g], lo = win_lo.data()[g];
                        const int64_t s_lo = std::max(c_min, lo);
                        const int64_t s_hi = std::min(c_max, lo + (ptr.data()[g + 1] - base) - 1);
                        const double* const here = table.data() + g * columns;
                        const double* const earlier = table.data() + (g - 1) * columns;
                        const double* const law = pmf.data() + base;
                        if (s_lo <= s_hi) {
                            const double u = open_unit(rng.next()) * here[j];
                            int64_t right = std::min(std::max(mode.data()[g], s_lo), s_hi);
                            int64_t left = right - 1;
                            double acc = 0.0;
                            int64_t last = -1;
                            while (right <= s_hi || left >= s_lo) {
                                if (right <= s_hi) {
                                    const double weight = law[right - lo] * earlier[j - right];
                                    if (weight > 0.0) {
                                        acc += weight;
                                        last = right;
                                        if (acc > u) {
                                            count = right;
                                            break;
                                        }
                                    }
                                    ++right;
                                }
                                if (left >= s_lo) {
                                    const double weight = law[left - lo] * earlier[j - left];
                                    if (weight > 0.0) {
                                        acc += weight;
                                        last = left;
                                        if (acc > u) {
                                            count = left;
                                            break;
                                        }
                                    }
                                    --left;
                                }
                            }
                            if (count < 0) count = last;      // rounding left the sum just below u
                        }
                        // Every weight underflowed.
                        if (count < 0) count = std::min(std::max(mode.data()[g], c_min), c_max);
                    }
                }
                const int64_t first = group_start.data()[g];
                for (int64_t t = n_g - count; t < n_g; ++t) {
                    const auto span = static_cast<uint64_t>(t + 1);
                    uint64_t prod = (rng.next() >> 32) * span;
                    if ((prod & kLow32) < span) {
                        const uint64_t floor = (0x100000000ull - span) % span;
                        while ((prod & kLow32) < floor) prod = (rng.next() >> 32) * span;
                    }
                    int64_t i = first + static_cast<int64_t>(prod >> 32);
                    if (marks[i] == stamp) i = first + t;
                    marks[i] = stamp;
                    buf[pos++] = members.data()[i];
                }
                j -= count;
            }
            merge_chosen(buf, always.data(), n_always, out.data() + row);
            row += per;
        }
    }
    epoch.data()[0] = stamp;
    return -1;
}

int64_t select_by_poisson(int64_t c_lo, int64_t c_hi, int64_t shots, int64_t chunk, States states, int64_t k,
                          In<int64_t> bin_ptr, In<double> bin_pmax, In<double> bin_log_keep, In<double> bin_prob,
                          In<int64_t> bin_member, In<int64_t> always, int64_t max_tries, Out<int64_t> out) {
    if (!g_tables_set.load(std::memory_order_acquire)) throw nb::value_error("fault_count: no logarithm tables");
    const auto n_bins = static_cast<int64_t>(bin_pmax.shape(0));
    const auto n_always = static_cast<int64_t>(always.shape(0));
    const int64_t per = k + n_always;
    check_blocks(c_lo, c_hi, shots, chunk, states, k, per, out.shape(0));
    nb::gil_scoped_release release;
    std::vector<int64_t> buf(static_cast<size_t>(k));
    for (int64_t c = c_lo; c < c_hi; ++c) {
        Rng rng(states.data() + 4 * c);
        const int64_t n_shots = std::min(chunk, shots - c * chunk);
        int64_t row = (c - c_lo) * chunk * per;
        for (int64_t shot = 0; shot < n_shots; ++shot) {
            int64_t tries = 0;
            while (true) {
                if (++tries > max_tries) return c;
                int64_t count = 0;
                bool over = false;
                for (int64_t b = 0; b < n_bins; ++b) {
                    const int64_t first = bin_ptr.data()[b];
                    const int64_t n_b = bin_ptr.data()[b + 1] - first;
                    const double pmax = bin_pmax.data()[b];
                    int64_t pos = -1;
                    while (true) {
                        const double skip = skip_unit(open_unit(rng.next()), bin_log_keep.data()[b], n_b - 1 - pos);
                        if (!(skip < static_cast<double>(n_b - 1 - pos))) break;
                        pos += 1 + static_cast<int64_t>(skip);
                        const double pm = bin_prob.data()[first + pos];
                        if (pm < pmax && !(open_unit(rng.next()) * pmax < pm)) continue;
                        if (count == k) {
                            over = true;
                            break;
                        }
                        buf[count++] = bin_member.data()[first + pos];
                    }
                    if (over) break;
                }
                if (count == k && !over) break;
            }
            merge_chosen(buf, always.data(), n_always, out.data() + row);
            row += per;
        }
    }
    return -1;
}

// ------------------------------------------------------------------ firing them

// The values of det and obs are residues mod q, so their bytes are the same read as unsigned.
template <class Visit>
void with_item_type(const Rows& det, const Rows& obs, Visit&& visit) {
    if (det.dtype().bits != obs.dtype().bits || det.shape(0) != obs.shape(0))
        throw nb::value_error("fault_count: det and obs do not match");
    switch (det.dtype().bits) {
        case 8: return visit(uint8_t{});
        case 16: return visit(uint16_t{});
        case 32: return visit(uint32_t{});
        case 64: return visit(uint64_t{});
        default: throw nb::value_error("fault_count: an unsupported dtype");
    }
}

// Adds inc, a residue, to entry t of a shot's detectors and observables.
template <class T>
inline void add_mod(T* det, T* obs, int64_t nd, int64_t t, int64_t inc, int64_t d) {
    T& entry = t < nd ? det[t] : obs[t - nd];
    const int64_t y = static_cast<int64_t>(entry) + inc;
    entry = static_cast<T>(y >= d ? y - d : y);
}

template <class P>
void fire_listed(int64_t c_lo, int64_t c_hi, Rows det, Rows obs, int64_t chunk, States states, In<int64_t> offsets,
                 In<int64_t> mechanism_index, In<int64_t> block_of, In<P> pack, int64_t d, uint64_t thresh,
                 uint64_t nprime, Info tab_info, In<uint64_t> tab_keep, In<int64_t> tab_alias, In<uint64_t> tab_coef,
                 Out<int64_t> coef_ptr, Out<int64_t> coef_out) {
    if (c_lo < 0 || c_hi < c_lo || chunk <= 0 || states.shape(1) != 4 || static_cast<size_t>(c_hi) > states.shape(0))
        throw nb::value_error("fault_count: blocks out of range");
    const auto shots = static_cast<int64_t>(det.shape(0));
    const auto nd = static_cast<int64_t>(det.shape(1));
    const auto no = static_cast<int64_t>(obs.shape(1));
    const auto d_u = static_cast<uint64_t>(d);
    const bool record = coef_ptr.shape(0) > 0;
    // The rows of these blocks, the fired mechanisms of them all, and what is recorded for them.
    const int64_t listed = std::max<int64_t>(std::min(shots, c_hi * chunk) - c_lo * chunk, 0);
    require(len_of(offsets) > listed, "fire_listed: offsets has the wrong length");
    const int64_t fired = offsets.data()[listed];
    require(len_of(mechanism_index) >= fired, "fire_listed: mechanism_index has the wrong length");
    require(len_of(tab_alias) == len_of(tab_keep), "fire_listed: tab_alias has the wrong length");
    if (record) {
        require(len_of(coef_ptr) > fired, "fire_listed: coef_ptr has the wrong length");
        require(len_of(coef_out) >= coef_ptr.data()[fired], "fire_listed: coef_out has the wrong length");
    }
    with_item_type(det, obs, [&](auto zero) {
        using T = decltype(zero);
        nb::gil_scoped_release release;
        T* const det_data = static_cast<T*>(det.data());
        T* const obs_data = static_cast<T*>(obs.data());
        const P* const words = pack.data();
        int64_t w = 0;
        for (int64_t c = c_lo; c < c_hi; ++c) {
            Rng rng(states.data() + 4 * c);
            const int64_t lo = c * chunk;
            const int64_t n_shots = std::min(chunk, shots - lo);
            const int64_t base = (c - c_lo) * chunk;
            for (int64_t s = 0; s < n_shots; ++s) {
                const int64_t shot = lo + s;
                T* const det_row = det_data + shot * nd;
                T* const obs_row = obs_data + shot * no;
                for (int64_t e = offsets.data()[base + s]; e < offsets.data()[base + s + 1]; ++e) {
                    int64_t at = block_of.data()[mechanism_index.data()[e]];
                    auto n_gen = static_cast<int64_t>(words[at++]);
                    int64_t coef = -1, alt = 0;
                    if (n_gen < 0) {
                        const int64_t tb = -n_gen - 1;
                        const int64_t* const info = tab_info.data() + tb * static_cast<int64_t>(tab_info.shape(1));
                        const int64_t n_rows = info[1];
                        if (n_rows > 1) {
                            uint64_t prod;
                            do {
                                prod = (rng.next() >> 32) * static_cast<uint64_t>(n_rows);
                            } while ((prod & kLow32) < static_cast<uint64_t>(info[4]));
                            alt = static_cast<int64_t>(prod >> 32);
                            if (rng.next() >= tab_keep.data()[info[0] + alt]) alt = tab_alias.data()[info[0] + alt];
                        }
                        n_gen = info[3];
                        coef = info[2] + alt * n_gen;
                    }
                    if (record) {
                        w = coef_ptr.data()[e];
                        if (coef >= 0) coef_out.data()[w] = alt;
                    }
                    for (int64_t j = 0; j < n_gen; ++j) {
                        const auto n_ent = static_cast<int64_t>(words[at++]);
                        uint64_t a;
                        if (coef < 0) {
                            uint64_t prod;
                            do {
                                prod = (rng.next() >> 32) * d_u;
                            } while ((prod & kLow32) < thresh);
                            a = prod >> 32;
                            if (record) coef_out.data()[w++] = static_cast<int64_t>(a);
                        } else {
                            a = tab_coef.data()[coef++];
                        }
                        if (a == 0) {
                            at += 2 * n_ent;
                            continue;
                        }
                        for (int64_t i = 0; i < n_ent; ++i, at += 2) {
                            const auto t = static_cast<int64_t>(words[at]);
                            int64_t inc;
                            if (nprime != 0) {
                                const uint64_t prod = a * static_cast<uint64_t>(words[at + 1]);
                                const uint64_t m = ((prod & kLow32) * nprime) & kLow32;
                                const uint64_t x = (prod + m * d_u) >> 32;
                                inc = static_cast<int64_t>(x >= d_u ? x - d_u : x);
                            } else {
                                inc = (static_cast<int64_t>(a) * static_cast<int64_t>(words[at + 1])) % d;
                            }
                            add_mod(det_row, obs_row, nd, t, inc, d);
                        }
                    }
                }
            }
        }
    });
}

// sdim.dem._replay_fired. The lists are checked by sdim.dem._apply_fired.
void replay_fired(Rows det, Rows obs, int64_t d, In<int64_t> offsets, In<int64_t> mechanism_index,
                  In<int64_t> coefficient_offsets, In<int64_t> coefficients, In<int64_t> gen_ptr, In<int64_t> ent_ptr,
                  In<int64_t> ent_tgt, In<int64_t> ent_val, In<int64_t> mech_table, Info tab_info,
                  In<uint64_t> tab_coef) {
    const auto shots = static_cast<int64_t>(det.shape(0));
    const auto nd = static_cast<int64_t>(det.shape(1));
    const auto no = static_cast<int64_t>(obs.shape(1));
    if (static_cast<int64_t>(offsets.shape(0)) != shots + 1) throw nb::value_error("replay_fired: offsets of the wrong length");
    const int64_t fired = offsets.data()[shots], n_mech = len_of(mech_table);
    require(len_of(mechanism_index) >= fired, "replay_fired: mechanism_index has the wrong length");
    require(len_of(coefficient_offsets) > fired, "replay_fired: coefficient_offsets has the wrong length");
    require(len_of(coefficients) >= coefficient_offsets.data()[fired],
            "replay_fired: coefficients has the wrong length");
    require(len_of(gen_ptr) == n_mech + 1, "replay_fired: gen_ptr has the wrong length");
    const int64_t n_gens = gen_ptr.data()[n_mech];
    require(len_of(ent_ptr) > n_gens, "replay_fired: ent_ptr has the wrong length");
    require(len_of(ent_tgt) >= ent_ptr.data()[n_gens], "replay_fired: ent_tgt has the wrong length");
    require(len_of(ent_val) >= ent_ptr.data()[n_gens], "replay_fired: ent_val has the wrong length");
    with_item_type(det, obs, [&](auto zero) {
        using T = decltype(zero);
        nb::gil_scoped_release release;
        for (int64_t s = 0; s < shots; ++s) {
            T* const det_row = static_cast<T*>(det.data()) + s * nd;
            T* const obs_row = static_cast<T*>(obs.data()) + s * no;
            for (int64_t e = offsets.data()[s]; e < offsets.data()[s + 1]; ++e) {
                const int64_t m = mechanism_index.data()[e];
                const int64_t first = coefficient_offsets.data()[e];
                const int64_t tb = mech_table.data()[m];
                const int64_t* const info =
                    tb < 0 ? nullptr : tab_info.data() + tb * static_cast<int64_t>(tab_info.shape(1));
                for (int64_t j = 0; j < gen_ptr.data()[m + 1] - gen_ptr.data()[m]; ++j) {
                    const int64_t a = tb < 0 ? coefficients.data()[first + j]
                                             : static_cast<int64_t>(
                                                   tab_coef.data()[info[2] + coefficients.data()[first] * info[3] + j]);
                    if (a == 0) continue;
                    const int64_t g = gen_ptr.data()[m] + j;
                    for (int64_t i = ent_ptr.data()[g]; i < ent_ptr.data()[g + 1]; ++i)
                        add_mod(det_row, obs_row, nd, ent_tgt.data()[i], (a * ent_val.data()[i]) % d, d);
                }
            }
        }
    });
}

// sdim.dem._pack_sizes.
template <class P>
void pack_sizes(In<P> pack, In<int64_t> block_start, In<int64_t> first_gen, In<int64_t> n_gens, Out<int64_t> sizes) {
    require(len_of(first_gen) == len_of(block_start), "pack_sizes: first_gen has the wrong length");
    require(len_of(n_gens) == len_of(block_start), "pack_sizes: n_gens has the wrong length");
    // Every block holds a generator, so sizes has at least one entry for each.
    require(len_of(sizes) >= len_of(block_start), "pack_sizes: sizes has the wrong length");
    nb::gil_scoped_release release;
    for (size_t k = 0; k < block_start.shape(0); ++k) {
        int64_t at = block_start.data()[k] + 1;
        const int64_t g = first_gen.data()[k];
        for (int64_t j = 0; j < n_gens.data()[k]; ++j) {
            const auto n = static_cast<int64_t>(pack.data()[at]);
            sizes.data()[g + j] = n;
            at += 1 + 2 * n;
        }
    }
}

void fault_count_tables(In<double> ln_c, In<double> ln_c_lo, In<double> inv_c, In<double> inv_k_hi,
                        In<double> inv_k_lo, double ln2, double ln2_lo) {
    if (ln_c.shape(0) != 256 || ln_c_lo.shape(0) != 256 || inv_c.shape(0) != 256 || inv_k_hi.shape(0) != 12
        || inv_k_lo.shape(0) != 12)
        throw nb::value_error("fault_count_tables: tables of the wrong size");
    if (g_tables_set.load(std::memory_order_acquire)) return;
    std::memcpy(g_tables.ln_c, ln_c.data(), sizeof(g_tables.ln_c));
    std::memcpy(g_tables.ln_c_lo, ln_c_lo.data(), sizeof(g_tables.ln_c_lo));
    std::memcpy(g_tables.inv_c, inv_c.data(), sizeof(g_tables.inv_c));
    std::memcpy(g_tables.inv_k_hi, inv_k_hi.data(), sizeof(g_tables.inv_k_hi));
    std::memcpy(g_tables.inv_k_lo, inv_k_lo.data(), sizeof(g_tables.inv_k_lo));
    g_tables.ln2 = ln2;
    g_tables.ln2_lo = ln2_lo;
    g_tables_set.store(true, std::memory_order_release);
}

}  // namespace

void bind_fault_count(nb::module_& m) {
    m.def("fault_count_tables", &fault_count_tables);
    m.def("group_pmfs", &group_pmfs);
    m.def("convolve_groups", &convolve_groups);
    m.def("alias_table", &alias_table);
    // The arrays a kernel writes must be the caller's own, never converted copies.
    const auto out = [](const char* name) { return nb::arg(name).noconvert(); };
    m.def("select_by_rejection", &select_by_rejection, "c_lo"_a, "c_hi"_a, "shots"_a, "chunk"_a, "states"_a, "k"_a,
          "accept"_a, "alias"_a, "thresh"_a, "counted"_a, "always"_a, "max_tries"_a, out("mark"), out("epoch"),
          out("out"));
    m.def("select_by_groups", &select_by_groups, "c_lo"_a, "c_hi"_a, "shots"_a, "chunk"_a, "states"_a, "k"_a,
          "group_n"_a, "group_start"_a, "cum_n"_a, "members"_a, "win_lo"_a, "ptr"_a, "pmf"_a, "mode"_a, "table"_a,
          "always"_a, out("mark"), out("epoch"), out("out"));
    m.def("select_by_poisson", &select_by_poisson, "c_lo"_a, "c_hi"_a, "shots"_a, "chunk"_a, "states"_a, "k"_a,
          "bin_ptr"_a, "bin_pmax"_a, "bin_log_keep"_a, "bin_prob"_a, "bin_member"_a, "always"_a, "max_tries"_a,
          out("out"));
    m.def("fire_listed", &fire_listed<int32_t>, "c_lo"_a, "c_hi"_a, out("det"), out("obs"), "chunk"_a, "states"_a,
          "offsets"_a, "mechanism_index"_a, "block_of"_a, nb::arg("pack").noconvert(), "d"_a, "thresh"_a, "nprime"_a,
          "tab_info"_a, "tab_keep"_a, "tab_alias"_a, "tab_coef"_a, out("coef_ptr"), out("coef_out"));
    m.def("fire_listed", &fire_listed<int64_t>, "c_lo"_a, "c_hi"_a, out("det"), out("obs"), "chunk"_a, "states"_a,
          "offsets"_a, "mechanism_index"_a, "block_of"_a, nb::arg("pack").noconvert(), "d"_a, "thresh"_a, "nprime"_a,
          "tab_info"_a, "tab_keep"_a, "tab_alias"_a, "tab_coef"_a, out("coef_ptr"), out("coef_out"));
    m.def("pack_sizes", &pack_sizes<int32_t>, nb::arg("pack").noconvert(), "block_start"_a, "first_gen"_a, "n_gens"_a,
          out("sizes"));
    m.def("pack_sizes", &pack_sizes<int64_t>, nb::arg("pack").noconvert(), "block_start"_a, "first_gen"_a, "n_gens"_a,
          out("sizes"));
    m.def("replay_fired", &replay_fired, out("det"), out("obs"), "d"_a, "offsets"_a, "mechanism_index"_a,
          "coefficient_offsets"_a, "coefficients"_a, "gen_ptr"_a, "ent_ptr"_a, "ent_tgt"_a, "ent_val"_a,
          "mech_table"_a, "tab_info"_a, "tab_coef"_a);
}

}  // namespace sdim_native
