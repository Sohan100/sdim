// The split of errors into parts on at most two detectors (sdim/_graphlike.py).
//
// `graphlike_split` gives the arrays of `_split_python` there, in the same order and bit for bit.
// The rule is described in that module. It takes every noise gate as its generators, writes each
// line of their span with lines of the same span on at most two detectors, and then splits what is
// left over the known parts of the whole model. Everything is computed on the entries of one gate
// at a time, so the cost is linear in the number of lines.
//
// Copyright 2021 Google LLC, Apache License 2.0, modified. The stages of the split and their order
// follow the error analyzer of Stim 1.16.0 (src/stim/simulators/error_analyzer.cc) and are written
// anew here for every prime q. THIRD_PARTY_NOTICES.txt names the functions and has the license.
#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <map>
#include <unordered_map>
#include <utility>
#include <vector>

#include "compile.hpp"
#include "dem_parts.hpp"
#include "numpy_out.hpp"

namespace nb = nanobind;
using namespace nb::literals;

namespace {

using I64 = nb::ndarray<const int64_t, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
using F64 = nb::ndarray<const double, nb::ndim<1>, nb::c_contig, nb::device::cpu>;

// "^" between two parts: a target after every other one, with the value 0.
constexpr int64_t kEnd = std::numeric_limits<int64_t>::max();

struct Entry {
    int64_t t, v;
    bool operator==(const Entry&) const = default;
};
using Vec = std::vector<Entry>;

struct Field {
    int64_t q;
    std::vector<int64_t> table;
    explicit Field(int64_t q_) : q(q_) {
        if (q > 4096) return;
        table.assign(static_cast<size_t>(q), 0);
        for (int64_t a = 1; a < q; ++a) table[static_cast<size_t>(a)] = euclid(a);
    }
    int64_t euclid(int64_t a) const {
        int64_t t = 0, new_t = 1, r = q, new_r = a;
        while (new_r != 0) {
            const int64_t k = r / new_r;
            t = std::exchange(new_t, t - k * new_t);
            r = std::exchange(new_r, r - k * new_r);
        }
        return t < 0 ? t + q : t;
    }
    int64_t inverse(int64_t a) const { return a == 1 ? 1 : table.empty() ? euclid(a) : table[static_cast<size_t>(a)]; }
    int64_t mul(int64_t a, int64_t b) const { return a == 1 ? b : b == 1 ? a : a * b % q; }
    int64_t sub(int64_t a, int64_t b) const { return a >= b ? a - b : a - b + q; }
    int64_t add(int64_t a, int64_t b) const { return a >= q - b ? a - (q - b) : a + b; }
};

// Compares two errors in Stim's order (`_order_key`): by targets, then by values.
int compare(const Entry* a, size_t na, const Entry* b, size_t nb) {
    const size_t n = std::min(na, nb);
    for (size_t i = 0; i < n; ++i)
        if (a[i].t != b[i].t) return a[i].t < b[i].t ? -1 : 1;
    if (na != nb) return na < nb ? -1 : 1;
    for (size_t i = 0; i < n; ++i)
        if (a[i].v != b[i].v) return a[i].v < b[i].v ? -1 : 1;
    return 0;
}

// The errors in order of first appearance, each its parts with kEnd between them.
struct Errors {
    std::vector<int64_t> ptr{0};
    Vec entries;
    std::vector<double> prob;
    std::vector<uint64_t> hash;
    std::vector<int64_t> slot = std::vector<int64_t>(1024, -1);

    size_t count() const { return prob.size(); }
    const Entry* at(size_t i) const { return entries.data() + ptr[i]; }
    size_t size(size_t i) const { return static_cast<size_t>(ptr[i + 1] - ptr[i]); }

    void grow() {
        std::vector<int64_t> wider(slot.size() * 2, -1);
        for (size_t i = 0; i < count(); ++i) {
            size_t s = hash[i] & (wider.size() - 1);
            while (wider[s] >= 0) s = (s + 1) & (wider.size() - 1);
            wider[s] = static_cast<int64_t>(i);
        }
        slot.swap(wider);
    }
    // Adds the error `key`, or merges p into the equal one.
    void add(const Vec& key, double p) {
        uint64_t h = key.size();
        for (const Entry& e : key) {
            h = (h ^ static_cast<uint64_t>(e.t)) * 0x9E3779B97F4A7C15ULL;
            h = (h ^ (h >> 29) ^ static_cast<uint64_t>(e.v)) * 0xBF58476D1CE4E5B9ULL;
            h ^= h >> 32;
        }
        size_t s = h & (slot.size() - 1);
        for (; slot[s] >= 0; s = (s + 1) & (slot.size() - 1)) {
            const auto i = static_cast<size_t>(slot[s]);
            if (hash[i] == h && size(i) == key.size() && std::equal(key.begin(), key.end(), at(i))) {
                prob[i] = sdim_native::merge_probabilities(prob[i], p);
                return;
            }
        }
        slot[s] = static_cast<int64_t>(count());
        entries.insert(entries.end(), key.begin(), key.end());
        ptr.push_back(static_cast<int64_t>(entries.size()));
        prob.push_back(p);
        hash.push_back(h);
        if (2 * count() > slot.size()) grow();
    }
};

void push_part(Vec& key, const Vec& part) {
    if (!key.empty()) key.push_back({kEnd, 0});
    key.insert(key.end(), part.begin(), part.end());
}

void scale(Vec& v, int64_t c, const Field& f) {
    if (c != 1)
        for (Entry& e : v) e.v = f.mul(e.v, c);
}

void normalize(Vec& key, const Field& f) { scale(key, f.inverse(key.front().v), f); }

// vector - c * other mod q.
Vec combined(const Vec& vector, int64_t c, const Vec& other, const Field& f) {
    Vec out;
    out.reserve(vector.size() + other.size());
    size_t i = 0, j = 0;
    while (i < vector.size() || j < other.size()) {
        if (j == other.size() || (i < vector.size() && vector[i].t < other[j].t)) {
            out.push_back(vector[i++]);
        } else {
            int64_t v = 0;
            const int64_t t = other[j].t;
            if (i < vector.size() && vector[i].t == t) v = vector[i++].v;
            v = f.sub(v, f.mul(c, other[j++].v));
            if (v != 0) out.push_back({t, v});
        }
    }
    return out;
}

// Step 1 for one gate at a time. The scratch arrays are kept between gates.
struct Gate {
    const Field& f;
    const int64_t q, nd;
    std::vector<int64_t> cols;           // the targets of the gate, increasing
    std::vector<int64_t> rows, low;      // the lines, and the combinations of the generators so far
    std::vector<int64_t> n_dets, first, second;   // of each line: its detectors, and the first two (columns)
    std::vector<int64_t> single, pairs, joined;
    std::vector<int64_t> left, sum;
    std::vector<std::pair<int64_t, int64_t>> chosen;           // (line, factor)
    std::vector<std::pair<int64_t, int64_t>> order;            // (line, column)
    int64_t m = 0, md = 0, n = 0;        // columns, detectors among them, lines

    Gate(const Field& f_, int64_t nd_) : f(f_), q(f_.q), nd(nd_) {}

    const int64_t* row(int64_t k) const { return rows.data() + k * m; }

    void expand(const int64_t* ent_ptr, int64_t g0, int64_t g1, const int64_t* tgt, const int64_t* val) {
        const int64_t s = g1 - g0;
        cols.assign(tgt + ent_ptr[g0], tgt + ent_ptr[g1]);
        std::sort(cols.begin(), cols.end());
        cols.erase(std::unique(cols.begin(), cols.end()), cols.end());
        m = static_cast<int64_t>(cols.size());
        md = std::lower_bound(cols.begin(), cols.end(), nd) - cols.begin();
        rows.clear();
        low.assign(static_cast<size_t>(m), 0);
        std::vector<int64_t>& g = sum;
        for (int64_t j = 0; j < s; ++j) {
            g.assign(static_cast<size_t>(m), 0);
            for (int64_t e = ent_ptr[g0 + j]; e < ent_ptr[g0 + j + 1]; ++e)
                g[static_cast<size_t>(std::lower_bound(cols.begin(), cols.end(), tgt[e]) - cols.begin())] = val[e];
            const size_t size = low.size(), at = rows.size();
            rows.resize(at + size);
            for (size_t r = 0; r < size; r += static_cast<size_t>(m))
                for (int64_t u = 0; u < m; ++u) rows[at + r + u] = f.add(low[r + u], g[u]);
            if (j + 1 == s) break;
            low.resize(size * static_cast<size_t>(q));
            std::copy(rows.begin() + at, rows.end(), low.begin() + size);
            for (size_t c = 2; c < static_cast<size_t>(q); ++c)
                for (size_t r = 0; r < size; r += static_cast<size_t>(m))
                    for (int64_t u = 0; u < m; ++u) low[c * size + r + u] = f.add(low[(c - 1) * size + r + u], g[u]);
        }
        n = m ? static_cast<int64_t>(rows.size()) / m : 0;
    }

    void classify() {
        n_dets.assign(static_cast<size_t>(n), 0);
        first.assign(static_cast<size_t>(n), -1);
        second.assign(static_cast<size_t>(n), -1);
        single.assign(static_cast<size_t>(md), -1);
        for (int64_t k = 0; k < n; ++k) {
            const int64_t* v = row(k);
            for (int64_t u = 0; u < md; ++u) {
                if (v[u] == 0) continue;
                if (n_dets[k] == 0) first[k] = u;
                if (n_dets[k] == 1) second[k] = u;
                ++n_dets[k];
            }
            if (n_dets[k] == 1 && single[first[k]] < 0) single[first[k]] = k;
        }
        pairs.clear();
        for (int64_t k = 0; k < n; ++k)
            if (n_dets[k] == 2 && !(single[first[k]] >= 0 && single[second[k]] >= 0)) pairs.push_back(k);
    }

    // The multiple of the pair k that cancels both of its detectors in `left`, or 0.
    int64_t fits(int64_t k) const {
        const int64_t a = first[k], b = second[k];
        if (left[a] == 0 || left[b] == 0) return 0;
        const int64_t c = f.mul(left[a], f.inverse(row(k)[a]));
        return f.mul(c, row(k)[b]) == left[b] ? c : 0;
    }

    // Two pairs for the four detectors in `left`, lowest detector first. The four can be halved in
    // three ways. The first pair of the list on each half stands for it, and of the ways that work the
    // one whose earlier pair comes first in the list wins.
    bool halves() {
        int64_t at[4], count = 0;
        for (int64_t u = 0; u < md; ++u)
            if (left[u] != 0) at[count++] = u;
        const auto listed = [&](int64_t a, int64_t b) {
            for (const int64_t k : pairs)
                if (first[k] == a && second[k] == b && fits(k)) return k;
            return int64_t(-1);
        };
        int64_t best = -1;
        for (int64_t mate = 1; mate < 4; ++mate) {
            const int64_t low = listed(at[0], at[mate]);
            const int64_t high = low < 0 ? -1 : listed(at[mate == 1 ? 2 : 1], at[mate == 3 ? 2 : 3]);
            if (high < 0 || (best >= 0 && best < std::min(low, high))) continue;
            best = std::min(low, high);
            chosen = {{low, fits(low)}, {high, fits(high)}};
        }
        return best >= 0;
    }

    // Whether pairs cover the detectors in `left` (n_left of them). The pairs go to `chosen`.
    bool cover(int64_t n_left) {
        chosen.clear();
        if (n_left == 0) return true;
        if (n_left == 2) {
            for (const int64_t a : pairs) {
                if (const int64_t c = fits(a)) {
                    chosen.push_back({a, c});
                    return true;
                }
            }
        }
        if (n_left == 4 && halves()) return true;
        if (q == 2) return false;
        // A chain: the lowest detector is cancelled with the next one that a pair joins to it.
        for (int64_t a = 0; a < md; ++a) {
            if (left[a] == 0) continue;
            int64_t k = -1;
            for (int64_t b = a + 1; b < md && k < 0; ++b)
                if (left[b] != 0) k = joined[static_cast<size_t>(a * md + b)];
            if (k < 0) return false;
            const int64_t c = f.mul(left[a], f.inverse(row(k)[a])), b = second[k];
            chosen.push_back({k, c});
            left[a] = 0;
            left[b] = f.sub(left[b], f.mul(c, row(k)[b]));
        }
        return true;
    }

    void push_row(Vec& key, const int64_t* v, int64_t c) const {
        if (!key.empty()) key.push_back({kEnd, 0});
        for (int64_t u = 0; u < m; ++u)
            if (v[u] != 0) key.push_back({cols[u], f.mul(v[u], c)});
    }

    // The parts of line k, scaled so that the first coefficient is 1. Empty for a zero line.
    void split(int64_t k, Vec& key) {
        key.clear();
        const int64_t* v = row(k);
        bool whole = n_dets[k] < 2;
        if (n_dets[k] == 2) whole = !(single[first[k]] >= 0 && single[second[k]] >= 0);
        if (!whole) {
            left.assign(static_cast<size_t>(md), 0);
            int64_t n_left = 0;
            for (int64_t u = 0; u < md; ++u) {
                if (v[u] != 0 && single[u] < 0) {
                    left[u] = v[u];
                    ++n_left;
                }
            }
            whole = !cover(n_left);
        }
        if (whole) {
            push_row(key, v, 1);
            if (!key.empty()) normalize(key, f);
            return;
        }
        order.clear();
        for (int64_t u = 0; u < md; ++u)
            if (v[u] != 0 && single[u] >= 0) order.push_back({single[u], u});
        std::sort(order.begin(), order.end());
        for (const auto& [line, u] : order) chosen.push_back({line, f.mul(v[u], f.inverse(row(line)[u]))});
        // The last part takes the observables that the parts miss, if any.
        sum.assign(v, v + m);
        for (const auto& [line, c] : chosen)
            for (int64_t u = md; u < m; ++u) sum[u] = f.sub(sum[u], f.mul(c, row(line)[u]));
        for (size_t i = 0; i + 1 < chosen.size(); ++i) push_row(key, row(chosen[i].first), chosen[i].second);
        const auto [line, c] = chosen.back();
        for (int64_t u = 0; u < m; ++u) {
            const int64_t x = f.mul(c, row(line)[u]);
            sum[u] = u < md ? x : f.add(x, sum[u]);
        }
        push_row(key, sum.data(), 1);
        normalize(key, f);
    }

    void find_joined() {
        if (q == 2) return;
        joined.assign(static_cast<size_t>(md * md), -1);
        for (const int64_t k : pairs) {
            int64_t& at = joined[static_cast<size_t>(first[k] * md + second[k])];
            if (at < 0) at = k;
        }
    }
};

// Steps 2 and 3: `_Known`.
struct Known {
    const Field& f;
    const int64_t nd;
    struct Part {
        Vec w;
        size_t owner;
    };
    std::unordered_map<int64_t, Part> single;
    std::map<std::pair<int64_t, int64_t>, std::map<int64_t, Part>> pair;

    int64_t dets(const Entry* w, size_t n) const {
        int64_t count = 0;
        while (static_cast<size_t>(count) < n && w[count].t < nd) ++count;
        return count;
    }

    Known(const Errors& errors, const Field& f_, int64_t nd_) : f(f_), nd(nd_) {
        auto put = [&](Part& at, bool fresh, Vec&& w, size_t i) {
            if (!fresh && compare(errors.at(i), errors.size(i), errors.at(at.owner), errors.size(at.owner)) < 0) return;
            at.w = std::move(w);
            at.owner = i;
        };
        for (size_t i = 0; i < errors.count(); ++i) {
            const Entry* e = errors.at(i);
            const size_t n = errors.size(i);
            for (size_t a = 0; a < n;) {
                size_t b = a;
                while (b < n && e[b].t != kEnd) ++b;
                const int64_t count = dets(e + a, b - a);
                if (count == 1 || count == 2) {
                    Vec w(e + a, e + b);
                    normalize(w, f);
                    if (count == 1) {
                        const auto [it, fresh] = single.try_emplace(w[0].t);
                        put(it->second, fresh, std::move(w), i);
                    } else {
                        const auto [it, fresh] = pair[{w[0].t, w[1].t}].try_emplace(w[1].v);
                        put(it->second, fresh, std::move(w), i);
                    }
                }
                a = b + 1;
            }
        }
    }

    // The known parts that can cancel the lowest detector of the vector, in the order of step 2.
    std::vector<const Vec*> first_parts(const Vec& vector, int64_t n, bool chains) const {
        std::vector<const Vec*> out;
        const Entry a = vector[0];
        for (int64_t j = 1; j < n; ++j) {
            const auto it = pair.find({a.t, vector[j].t});
            if (it == pair.end()) continue;
            if (chains) {
                for (const auto& known : it->second) out.push_back(&known.second.w);
            } else if (const Vec* w = known_pair(a, vector[j])) {
                out.push_back(w);
            }
        }
        const auto it = single.find(a.t);
        if (it != single.end()) out.push_back(&it->second.w);
        return out;
    }

    // Step 2: parts that add up to the vector, observables included. False after `steps` vectors.
    bool search(Vec vector, bool chains, int64_t steps, std::vector<Vec>& out) const {
        struct Open {
            Vec before;
            std::vector<const Vec*> untried;
            size_t next;
        };
        std::vector<Open> open;    // one per part in `out`, and the vector that is tried now
        out.clear();
        while (!vector.empty()) {
            const int64_t n = dets(vector.data(), vector.size());
            if (n > 0 && --steps >= 0) {
                auto untried = first_parts(vector, n, chains);
                open.push_back({std::move(vector), std::move(untried), 0});
            }
            // Back to the last vector that has a part left to try.
            while (!open.empty() && open.back().next == open.back().untried.size()) open.pop_back();
            if (open.empty()) {
                out.clear();
                return false;
            }
            Open& at = open.back();
            out.resize(open.size() - 1);
            const Vec& w = *at.untried[at.next++];
            out.push_back(w);
            scale(out.back(), at.before[0].v, f);
            vector = combined(at.before, at.before[0].v, w, f);
        }
        return true;
    }

    // Step 3. `open` holds the entries of the vector that no part has taken. Its first one leaves with
    // the first of the others that a known pair joins to it, or goes to `lone`. The new part is what
    // the known parts leave of the vector.
    bool with_remnant(const Vec& vector, std::vector<Vec>& out) const {
        const auto n = static_cast<std::ptrdiff_t>(dets(vector.data(), vector.size()));
        std::vector<Entry> open(vector.begin(), vector.begin() + n), lone;
        while (!open.empty()) {
            const Entry a = open.front();
            open.erase(open.begin());
            const Vec* w = nullptr;
            const auto mate = std::find_if(open.begin(), open.end(), [&](const Entry& b) {
                w = known_pair(a, b);
                return w != nullptr;
            });
            if (mate == open.end()) {
                lone.push_back(a);
                continue;
            }
            open.erase(mate);
            out.push_back(*w);
            scale(out.back(), a.v, f);
        }
        const auto unknown = std::count_if(lone.begin(), lone.end(), [&](const Entry& a) { return !single.count(a.t); });
        if (unknown > 2) {
            out.clear();
            return false;
        }
        for (const Entry& a : lone) {
            const auto it = single.find(a.t);
            if (it == single.end()) continue;
            out.push_back(it->second.w);
            scale(out.back(), a.v, f);
        }
        Vec rest = vector;
        for (const Vec& w : out) rest = combined(rest, 1, w, f);
        if (!rest.empty()) out.push_back(std::move(rest));
        return true;
    }

    // The known part that cancels both entries when it is taken a.v times, or null.
    const Vec* known_pair(const Entry& a, const Entry& b) const {
        const auto it = pair.find({a.t, b.t});
        if (it == pair.end()) return nullptr;
        const auto exact = it->second.find(f.mul(b.v, f.inverse(a.v)));
        return exact == it->second.end() ? nullptr : &exact->second.w;
    }
};

bool is_large(const Errors& errors, size_t i, int64_t nd) {
    int64_t count = 0;
    const Entry* e = errors.at(i);
    for (size_t k = 0; k < errors.size(i); ++k) {
        count = e[k].t == kEnd ? 0 : count + (e[k].t < nd);
        if (count > 2) return true;
    }
    return false;
}

// Steps 2 and 3 for every error that has a part on three detectors or more.
void split_over_model(Errors& errors, const Field& f, int64_t nd, bool remnant, int64_t max_steps) {
    std::vector<size_t> large;
    for (size_t i = 0; i < errors.count(); ++i)
        if (is_large(errors, i, nd)) large.push_back(i);
    if (large.empty()) return;
    const Known known(errors, f, nd);
    std::vector<Vec> changed;
    std::vector<Vec> parts;
    for (const size_t i : large) {
        Vec key;
        const Entry* e = errors.at(i);
        const size_t n = errors.size(i);
        for (size_t a = 0; a < n;) {
            size_t b = a;
            while (b < n && e[b].t != kEnd) ++b;
            const Vec w(e + a, e + b);
            bool found = known.search(w, false, max_steps, parts);
            if (!found && f.q > 2) found = known.search(w, true, max_steps, parts);
            if (!found) {
                parts.clear();
                found = remnant && known.dets(w.data(), w.size()) > 2 && known.with_remnant(w, parts);
            }
            if (!found) parts = {w};
            for (const Vec& part : parts) push_part(key, part);
            a = b + 1;
        }
        normalize(key, f);
        changed.push_back(std::move(key));
    }
    Errors out;
    size_t next = 0;
    Vec key;
    for (size_t i = 0; i < errors.count(); ++i) {
        if (next < large.size() && large[next] == i) {
            ++next;
            continue;
        }
        key.assign(errors.at(i), errors.at(i) + errors.size(i));
        out.add(key, errors.prob[i]);
    }
    for (size_t j = 0; j < large.size(); ++j) out.add(changed[j], errors.prob[large[j]]);
    errors = std::move(out);
}

nb::tuple graphlike_split(int64_t q, int64_t nd, I64 gen_ptr, I64 ent_ptr, I64 tgt, I64 val, F64 line_prob,
                          I64 code_ptr, F64 code_prob, bool remnant, int64_t max_steps) {
    const auto n_gates = static_cast<int64_t>(line_prob.size());
    auto offsets = [](const I64& ptr, int64_t n, size_t end) {
        if (static_cast<int64_t>(ptr.size()) != n + 1 || ptr.data()[0] != 0) return false;
        for (int64_t i = 0; i < n; ++i)
            if (ptr.data()[i + 1] < ptr.data()[i]) return false;
        return static_cast<uint64_t>(ptr.data()[n]) == end;
    };
    if (q < 2 || q >= int64_t{1} << 31 || nd < 0 || ent_ptr.size() < 1 || tgt.size() != val.size() ||
        !offsets(gen_ptr, n_gates, ent_ptr.size() - 1) ||
        !offsets(ent_ptr, static_cast<int64_t>(ent_ptr.size()) - 1, tgt.size()) ||
        !offsets(code_ptr, n_gates, code_prob.size()))
        throw nb::value_error("graphlike_split: inconsistent arrays");
    for (size_t e = 0; e < tgt.size(); ++e)
        if (tgt.data()[e] < 0 || tgt.data()[e] == kEnd || val.data()[e] < 1 || val.data()[e] >= q)
            throw nb::value_error("graphlike_split: an entry out of range");
    std::vector<double> prob;
    std::vector<int64_t> error_ptr{0}, part_ptr{0}, out_tgt, out_val, unsplit;
    {
        nb::gil_scoped_release release;
        const Field f(q);
        Errors errors;
        Gate gate(f, nd);
        Vec key;
        for (int64_t i = 0; i < n_gates; ++i) {
            const int64_t g0 = gen_ptr.data()[i], g1 = gen_ptr.data()[i + 1];
            const int64_t c0 = code_ptr.data()[i], c1 = code_ptr.data()[i + 1];
            if (g0 == g1) continue;
            gate.expand(ent_ptr.data(), g0, g1, tgt.data(), val.data());
            if (c0 < c1 && gate.n > c1 - c0) throw nb::value_error("graphlike_split: too few line probabilities");
            gate.classify();
            gate.find_joined();
            for (int64_t k = 0; k < gate.n; ++k) {
                const double p = c0 < c1 ? code_prob.data()[c0 + k] : line_prob.data()[i];
                if (!(p > 0.0)) continue;
                gate.split(k, key);
                if (!key.empty()) errors.add(key, p);
            }
        }
        split_over_model(errors, f, nd, remnant, max_steps);
        for (size_t i = 0; i < errors.count(); ++i) {
            int64_t count = 0;
            for (size_t k = 0; k <= errors.size(i); ++k) {
                if (k < errors.size(i) && errors.at(i)[k].t != kEnd) {
                    const Entry& e = errors.at(i)[k];
                    count += e.t < nd;
                    out_tgt.push_back(e.t);
                    out_val.push_back(e.v);
                    continue;
                }
                if (count > 2) unsplit.push_back(static_cast<int64_t>(part_ptr.size()) - 1);
                count = 0;
                part_ptr.push_back(static_cast<int64_t>(out_tgt.size()));
            }
            error_ptr.push_back(static_cast<int64_t>(part_ptr.size()) - 1);
        }
        prob = std::move(errors.prob);
    }
    return nb::make_tuple(sdim_native::numpy_array(std::move(prob)), sdim_native::numpy_array(std::move(error_ptr)),
                          sdim_native::numpy_array(std::move(part_ptr)), sdim_native::numpy_array(std::move(out_tgt)),
                          sdim_native::numpy_array(std::move(out_val)), sdim_native::numpy_array(std::move(unsplit)));
}

}  // namespace

namespace sdim_native {

void bind_graphlike_split(nb::module_& m) {
    m.def("graphlike_split", &graphlike_split, "q"_a, "nd"_a, "gen_ptr"_a.noconvert(), "ent_ptr"_a.noconvert(),
          "tgt"_a.noconvert(), "val"_a.noconvert(), "line_prob"_a.noconvert(), "code_ptr"_a.noconvert(),
          "code_prob"_a.noconvert(), "remnant"_a, "max_steps"_a,
          "The errors of a model split into parts on at most two detectors (see graphlike_split.cpp).");
}

}  // namespace sdim_native
