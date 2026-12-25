// frame_reference_prep (frame_fused.cpp) and store_sums (store_detectors.cpp) for a circuit held with its
// loops. The passes read each stored row once. What they give is then written out round by round, with the
// records, noise gates and positions of the rounds before added.
#include "circuit_store.hpp"
#include "compile.hpp"
#include "dem_parts.hpp"
#include "frame_parts.hpp"
#include "numpy_out.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <limits>
#include <map>
#include <new>
#include <vector>

#if defined(__linux__)
#include <sys/mman.h>
#endif

namespace nb = nanobind;
using namespace nb::literals;

namespace sdim_native {
namespace {

constexpr int64_t kMost = int64_t{1} << 31;     // operations written out: more go the way that raises

// How many of each kind there are, in a part of the circuit or before one.
struct Place {
    int64_t raw = 0, ir = 0, op = 0, record = 0, measured = 0, noise = 0, detector = 0, term = 0;
    template <class F> static void each(Place& a, const Place& b, F f) {
        f(a.raw, b.raw), f(a.ir, b.ir), f(a.op, b.op), f(a.record, b.record);
        f(a.measured, b.measured), f(a.noise, b.noise), f(a.detector, b.detector), f(a.term, b.term);
    }
    Place operator-(const Place& b) const {
        Place out = *this;
        each(out, b, [](int64_t& x, int64_t y) { x -= y; });
        return out;
    }
    // Adds b n times. False where the operations are too many.
    bool add(const Place& b, int64_t n) {
        bool fits = true;
        each(*this, b, [&](int64_t& x, int64_t y) {
            if (y && n > (kMost - x) / y) fits = false;
            else x += y * n;
        });
        return fits;
    }
};

// Rows [first, last) of the plain rows, or a loop of `times` rounds of `body`.
struct Part {
    int64_t times = 0, first = 0, last = 0;
    std::vector<Part> body;
    Place size;         // of the rows, or of one round
};

struct Sum {
    int64_t kind, first, last;      // its terms in Rows::records
    bool logical;
};

// The rows of a store without those of the loops, each once, and the loops around them.
struct Rows {
    std::vector<int64_t> ends, gates, kinds, qudits, targets;
    nb::list params;
    std::vector<Part> parts;
    // Per detector or observable its sum: a record from 0 on, or one counted back from where it stands.
    std::vector<Sum> sums;
    std::vector<int64_t> records;
    nb::list sum_kinds;     // the source of the sum, or a tuple of coefficients
    nb::dict sources;
    std::map<std::vector<int64_t>, int64_t> shapes;
};

// The sum of row i, a detector or observable. False for one that the caller reads one by one.
bool read_sum(nb::handle store, const StoreView& view, int64_t i, nb::handle sum_of, Rows& out) {
    static PyObject* expr = PyUnicode_InternFromString("expr");
    const StoreRow& row = view.rows[i];
    Sum sum{0, static_cast<int64_t>(out.records.size()), 0, row.gate == 20};
    if (row.param <= -2) {
        const int64_t block = -2 - row.param;
        if (block >= view.term_blocks || row.head >= PyList_GET_SIZE(view.heads)) return false;
        PyObject* head = PyList_GET_ITEM(view.heads, row.head);
        PyObject* keys = PyTuple_GET_ITEM(head, 4);
        if (PyTuple_GET_SIZE(keys) != 1 || PyTuple_GET_ITEM(keys, 0) != expr
            || PyTuple_GET_ITEM(PyTuple_GET_ITEM(head, 5), 0) != Py_None)
            return false;
        const int64_t first = block ? view.term_ends[block - 1] : 0, last = view.term_ends[block];
        if (first < 0 || last <= first || last > view.term_ends[view.term_blocks - 1]) return false;
        std::vector<int64_t> coefs;
        for (int64_t t = first; t < last; ++t) {
            // A lookback, so it is the same distance from each round.
            out.records.push_back(view.terms[2 * t]);
            coefs.push_back(view.terms[2 * t + 1]);
        }
        const auto [found, fresh] = out.shapes.try_emplace(coefs, static_cast<int64_t>(nb::len(out.sum_kinds)));
        if (fresh) {
            nb::list some;
            for (const int64_t c : coefs) some.append(c);
            out.sum_kinds.append(nb::tuple(some));
        }
        sum.kind = found->second;
    } else {
        // (source, its records): Python code, after which the caller reads the store again.
        nb::object read = sum_of(row_params_to_read(store, i));
        if (read.is_none()) return false;
        nb::tuple pair = nb::cast<nb::tuple>(read);
        nb::object source = pair[0];
        if (!out.sources.contains(source)) {
            out.sources[source] = nb::len(out.sum_kinds);
            out.sum_kinds.append(source);
        }
        sum.kind = nb::cast<int64_t>(out.sources[source]);
        for (nb::handle r : nb::cast<nb::tuple>(pair[1])) out.records.push_back(nb::cast<int64_t>(r));
    }
    sum.last = static_cast<int64_t>(out.records.size());
    std::vector<int64_t> sorted(out.records.begin() + sum.first, out.records.end());
    std::sort(sorted.begin(), sorted.end());
    if (sorted.empty() || std::adjacent_find(sorted.begin(), sorted.end()) != sorted.end()) return false;
    out.sums.push_back(sum);
    return true;
}

bool read_rows(nb::handle store, StoreView& view, int64_t from, int64_t to, nb::handle sum_of, Rows& out,
               std::vector<Part>& parts) {
    for (int64_t i = from; i < to; ++i) {
        const StoreRow row = view.rows[i];
        if (row.gate == kLoopGate) {
            if (row.param < 1 || row.body < 0 || row.body >= to - i) return false;
            Part loop;
            loop.times = row.param;
            if (!read_rows(store, view, i + 1, i + 1 + row.body, sum_of, out,
                           loop.body))
                return false;
            parts.push_back(std::move(loop));
            i += row.body;
            continue;
        }
        if (row.gate < 0 || (row.kind & kOddRow)) return false;
        const int64_t start = view.start(i), size = row.end - start;
        const int64_t at = static_cast<int64_t>(out.gates.size());
        if (parts.empty() || parts.back().times) {
            parts.emplace_back();
            parts.back().first = at;
        }
        parts.back().last = at + 1;
        for (int which = 0; which < 2; ++which) {
            const Operands& from_column = which ? view.targets : view.qudits;
            auto& column = which ? out.targets : out.qudits;
            const bool has = row.kind & (which ? kHasTargets : kHasQudits);
            for (int64_t j = start; j < row.end; ++j) {
                const int64_t value = has ? from_column.at(j) : 0;
                if (value < 0) return false;    // counted from the last qudit
                column.push_back(value);
            }
        }
        out.ends.push_back(static_cast<int64_t>(out.qudits.size()));
        out.gates.push_back(row.gate);
        out.kinds.push_back(row.kind & (kHasQudits | kHasTargets));
        if (row.gate == 19 || row.gate == 20) {
            if (size != 1 || !read_sum(store, view, i, sum_of, out)) return false;
            out.params.append(nb::none());
        } else {
            out.params.append(row_params_to_read(store, i));
        }
        const std::int64_t count = view.count;
        if (!view.read(store.ptr())) throw nb::python_error();
        if (view.count != count) return false;
    }
    return true;
}

PartsInt64 span_of(const std::vector<int64_t>& v) {
    const size_t shape[1] = {v.size()};
    return PartsInt64(v.data(), 1, shape);
}

// One buffer for all that is written out. In fresh memory the kernel's work on each small page takes longer
// than the writing, so a large buffer asks for huge pages.
class Buffer {
public:
    explicit Buffer(size_t bytes) {
        constexpr size_t huge = size_t{1} << 21;
        const bool large = bytes >= 2 * huge;
        const size_t align = large ? huge : 64;
        size_ = (bytes + align - 1) / align * align + (bytes == 0 ? align : 0);
        data_ = static_cast<char*>(::operator new(size_, std::align_val_t(align)));
#if defined(__linux__) && defined(MADV_HUGEPAGE)
        if (large) (void)madvise(data_, size_, MADV_HUGEPAGE);
#endif
        owner_ = large ? nb::capsule(data_, [](void* p) noexcept { ::operator delete(p, std::align_val_t(huge)); })
                       : nb::capsule(data_, [](void* p) noexcept { ::operator delete(p, std::align_val_t(64)); });
    }
    template <class T> T* take(int64_t n) {
        char* at = data_ + used_;
        used_ += bytes_for(n);
        return reinterpret_cast<T*>(at);
    }
    // Room for n values of at most 8 bytes, to the next cache line.
    static size_t bytes_for(int64_t n) { return (static_cast<size_t>(n) * 8 + 63) / 64 * 64; }
    const nb::capsule& owner() const { return owner_; }

private:
    char* data_ = nullptr;
    size_t size_ = 0, used_ = 0;
    nb::capsule owner_;
};

template <class T> struct Column {
    T* data;
    int64_t size;
    Column(Buffer& buffer, int64_t n) : data(buffer.take<T>(n)), size(n) {}
    T& operator[](int64_t i) { return data[i]; }
    nb::object array(const Buffer& buffer) const { return numpy_wrap<T>(data, static_cast<size_t>(size), 0, buffer.owner()); }
};

// Everything that is written out, and what it is copied from.
struct Writer {
    const Rows& rows;
    const std::vector<Place>& at;       // before each plain row
    const StoreIr& ir;
    PartsInt64 op, qa, qb, pa, pb, record_ops, record_qudit, measurement_rows, noise_ops;
    const Place total;
    Buffer buffer;
    Column<int64_t> gate_ids, o_op, o_qa, o_qb, o_pa, o_pb, o_zf, o_record_ops, o_record_qudit, o_record_round,
        o_measurement_rows, o_noise_ops, noise_kind, noise_mode, table_offset, table_size, sum_kind, sum_offsets, records;
    Column<double> log_q;
    Column<uint8_t> logical;
    std::vector<int64_t> rounds;
    Place done;
    bool tables, ok = true;

    Writer(const Rows& r, const std::vector<Place>& a, const StoreIr& i, const std::vector<PartsInt64>& once,
           const Place& t, int64_t n, bool with_tables)
        : rows(r), at(a), ir(i), op(once[0]), qa(once[1]), qb(once[2]), pa(once[3]), pb(once[4]), record_ops(once[5]),
          record_qudit(once[6]), measurement_rows(once[7]), noise_ops(once[8]), total(t), buffer(bytes(t, with_tables)), gate_ids(buffer, t.ir), o_op(buffer, t.op),
          o_qa(buffer, t.op), o_qb(buffer, t.op), o_pa(buffer, t.op), o_pb(buffer, t.op), o_zf(buffer, t.op), o_record_ops(buffer, t.record), o_record_qudit(buffer, t.record),
          o_record_round(buffer, t.record), o_measurement_rows(buffer, t.measured), o_noise_ops(buffer, t.noise), noise_kind(buffer, t.noise),
          noise_mode(buffer, t.noise), table_offset(buffer, with_tables ? t.noise : 0), table_size(buffer, with_tables ? t.noise : 0),
          sum_kind(buffer, t.detector), sum_offsets(buffer, t.detector + 1), records(buffer, t.term), log_q(buffer, t.noise), logical(buffer, t.detector),
          rounds(static_cast<size_t>(n), 0), tables(with_tables) {
        sum_offsets[0] = 0;
    }

    static size_t bytes(const Place& t, bool with_tables) {
        const auto of = [](int64_t n) { return Buffer::bytes_for(n); };
        return of(t.ir) + 6 * of(t.op) + 3 * of(t.record) + of(t.measured) + (with_tables ? 6 : 4) * of(t.noise)
               + 2 * of(t.detector) + of(t.detector + 1) + of(t.term);
    }

    template <class T> static void copy(Column<T>& to, int64_t where, const T* from, int64_t first, int64_t last) {
        std::copy(from + first, from + last, to.data + where);
    }
    static void moved(Column<int64_t>& to, int64_t where, const int64_t* from, int64_t first, int64_t last, int64_t by) {
        int64_t* out = to.data + where;
        for (int64_t j = first; j < last; ++j) out[j - first] = from[j] + by;
    }

    void write(const std::vector<Part>& parts) {
        for (const Part& part : parts) {
            if (part.times) {
                for (int64_t r = 0; r < part.times && ok; ++r) write(part.body);
            } else {
                plain(part);
            }
            if (!ok) return;
        }
    }

    void plain(const Part& part) {
        const Place &a = at[part.first], &b = at[part.last];
        copy(gate_ids, done.ir, ir.ir.data(), a.ir, b.ir);
        copy(o_op, done.op, op.data(), a.op, b.op);
        copy(o_qa, done.op, qa.data(), a.op, b.op);
        copy(o_qb, done.op, qb.data(), a.op, b.op);
        copy(o_pa, done.op, pa.data(), a.op, b.op);
        copy(o_pb, done.op, pb.data(), a.op, b.op);
        const int64_t by_op = done.op - a.op, by_record = done.record - a.record, by_noise = done.noise - a.noise;
        for (int64_t j = a.record; j < b.record; ++j) {
            const int64_t out = done.record + j - a.record, q = record_qudit.data()[j], k = record_ops.data()[j] + by_op;
            o_record_ops[out] = k;
            o_record_qudit[out] = q;
            o_record_round[out] = rounds[static_cast<size_t>(q)]++;
            o_pa[k] = out;
        }
        for (int64_t j = a.noise; j < b.noise; ++j) {
            const int64_t k = noise_ops.data()[j] + by_op;
            o_noise_ops[j + by_noise] = k;
            o_pa[k] = j + by_noise;
        }
        moved(o_measurement_rows, done.measured, measurement_rows.data(), a.measured, b.measured, by_record);
        copy(noise_kind, done.noise, ir.noise_kind.data(), a.noise, b.noise);
        copy(noise_mode, done.noise, ir.noise_mode.data(), a.noise, b.noise);
        copy(log_q, done.noise, ir.noise_log_q.data(), a.noise, b.noise);
        if (tables) {
            copy(table_offset, done.noise, ir.noise_table_offset.data(), a.noise, b.noise);
            copy(table_size, done.noise, ir.noise_table_size.data(), a.noise, b.noise);
        }
        int64_t term = done.term;
        for (int64_t j = a.detector; j < b.detector; ++j) {
            const Sum& sum = rows.sums[static_cast<size_t>(j)];
            const int64_t out = done.detector + j - a.detector, seen = done.measured + ir.detector_seen[j] - a.measured;
            for (int64_t t = sum.first; t < sum.last; ++t) {
                const int64_t r = rows.records[static_cast<size_t>(t)], record = r < 0 ? r + seen : r;
                if (record < 0 || record >= seen) ok = false;
                records[term++] = record;
            }
            sum_offsets[out + 1] = term;
            sum_kind[out] = sum.kind;
            logical[out] = sum.logical;
        }
        done.add(b - a, 1);
    }

    // The flags of the parts, which end before op `end`, from the last to the first.
    void flags(const std::vector<Part>& parts, int64_t end, std::vector<uint8_t>& live) {
        for (size_t p = parts.size(); p-- > 0;) {
            const Part& part = parts[p];
            const int64_t size = part.size.op;
            if (!part.times) {
                end -= size;
                z_liveness(static_cast<size_t>(size), o_op.data + end, o_qa.data + end, o_qb.data + end,
                           o_zf.data + end, live);
                continue;
            }
            for (int64_t r = part.times; r-- > 0;) {
                const std::vector<uint8_t> after = live;
                flags(part.body, end, live);
                end -= size;
                if (live != after) continue;
                // The rounds before this one end in the same state.
                const int64_t* round = o_zf.data + end;
                for (; r > 0; --r) {
                    end -= size;
                    std::copy(round, round + size, o_zf.data + end);
                }
                break;
            }
        }
    }
};

bool measure(std::vector<Part>& parts, const std::vector<Place>& at, Place& total) {
    for (Part& part : parts) {
        if (part.times) {
            if (!measure(part.body, at, part.size) || !total.add(part.size, part.times)) return false;
        } else {
            part.size = at[part.last] - at[part.first];
            if (!total.add(part.size, 1)) return false;
        }
    }
    return true;
}

// (records, the store_ir tuple without its IR array, detectors and store, the IR's gate ids, the
// prepare_frame tuple, whether the plan uses Z, store_sums's tuple) of a store with its loops: what
// frame_reference_prep and store_sums give when the loops are written out. None where one of them gives
// None, for a qudit counted from the last one, and for a detector that sum_of doesn't read: given its
// params, it returns (source, records), or None.
nb::object loop_reference_prep(nb::handle store, int64_t n, int64_t d, nb::handle dimension,
                               nb::handle probability_mode, PartsBool non_clifford, PartsInt64 one_table,
                               PartsInt64 two_table, PartsBool annotation_table, PartsBool pauli_table,
                               PartsInt64 pauli_a, PartsInt64 pauli_b, int64_t skip_code, PartsBool frame_table,
                               PartsBool two_qudit_frame_table, nb::handle table_row, bool reuse_table_rows,
                               nb::handle sum_of) {
    check_store(store);
    StoreView view;
    if (!view.read(store.ptr())) throw nb::python_error();
    if (!PyLong_CheckExact(dimension.ptr())) return nb::none();
    Rows rows;
    if (!read_rows(store, view, 0, view.count, sum_of, rows, rows.parts)) return nb::none();
    for (const int64_t g : rows.gates)
        if (static_cast<uint64_t>(g) < non_clifford.shape(0) && non_clifford.data()[g]) return nb::none();
    const PartsInt64 ends = span_of(rows.ends), gates = span_of(rows.gates), kinds = span_of(rows.kinds),
                     qudits = span_of(rows.qudits), targets = span_of(rows.targets);
    RunnerStats stats;
    nb::object program = store_runner_program_scan(ends, gates, kinds, qudits, targets, n, d, one_table, two_table,
                                                   annotation_table, pauli_table, pauli_a, pauli_b, skip_code, &stats);
    if (program.is_none() || stats.negative) return nb::none();
    StoreIr ir;
    FrameOperands operands;
    auto span = [](const std::vector<int64_t>& v) { return I64Span{v.data(), v.size()}; };
    if (!store_ir_core(span(rows.ends), span(rows.gates), span(rows.kinds), rows.params.ptr(), span(rows.qudits),
                       span(rows.targets), n, dimension, probability_mode, ir, false, table_row, reuse_table_rows,
                       &operands))
        return nb::none();
    nb::object once = prepare_frame_rows(ir.ir.data(), operands.qudit.data(), operands.target.data(),
                                         operands.scalar.data(), ir.ir.size(), frame_table, non_clifford,
                                         two_qudit_frame_table, std::numeric_limits<int64_t>::max(), n, d, nullptr);
    if (once.is_none() || PyUnicode_Check(nb::borrow<nb::tuple>(once)[0].ptr())) return nb::none();
    std::vector<PartsInt64> columns;
    for (int k : {0, 1, 2, 3, 4, 7, 8, 10, 11}) columns.push_back(nb::cast<PartsInt64>(nb::borrow<nb::tuple>(once)[k]));

    std::vector<Place> at(rows.gates.size() + 1);
    for (size_t b = 0; b < rows.gates.size(); ++b) {
        const int64_t g = rows.gates[b], size = rows.ends[b] - (b ? rows.ends[b - 1] : 0);
        Place& next = at[b + 1] = at[b];
        next.raw += size;
        if (g != 0) next.ir += size;
        if (g != 0 && static_cast<uint64_t>(g) < frame_table.shape(0) && frame_table.data()[g]) next.op += size;
        if (g == 14 || g == 15 || g == 16) next.record += size;
        if (g == 14 || g == 15) next.measured += size;
        if (g == 17 || g == 18) next.noise += size;
        if (g == 19 || g == 20) {
            const Sum& sum = rows.sums[static_cast<size_t>(next.detector++)];
            next.term += sum.last - sum.first;
        }
    }
    const Place& last = at.back();
    if (last.ir != static_cast<int64_t>(ir.ir.size()) || last.op != static_cast<int64_t>(columns[0].shape(0))
        || last.record != static_cast<int64_t>(columns[5].shape(0)) || last.noise != static_cast<int64_t>(columns[8].shape(0))
        || last.measured != static_cast<int64_t>(columns[7].shape(0)) || last.noise != static_cast<int64_t>(ir.noise_kind.size())
        || last.detector != static_cast<int64_t>(ir.detector_seen.size()))
        return nb::none();
    Place total;
    if (!measure(rows.parts, at, total)) return nb::none();
    const bool tables = table_row.is_valid() && !table_row.is_none();
    Writer out(rows, at, ir, columns, total, n, tables);
    out.write(rows.parts);
    if (!out.ok) return nb::none();
    std::vector<uint8_t> live(static_cast<size_t>(n), 0);
    out.flags(rows.parts, total.op, live);
    bool z_used = std::any_of(live.begin(), live.end(), [](uint8_t x) { return x != 0; });
    for (int64_t k = 0; k < total.op && !z_used; ++k) z_used = out.o_zf[k] != 0;

    auto ints = [&](const auto& column) { return column.array(out.buffer); };
    nb::object nothing = nb::none(), kind = ints(out.noise_kind), mode = ints(out.noise_mode),
               log_q = ints(out.log_q), fast;
    if (tables)
        fast = nb::make_tuple(nothing, kind, mode, log_q, nothing, nothing, total.measured,
                              ints(out.table_offset), ints(out.table_size), nothing);
    else
        fast = nb::make_tuple(nothing, kind, mode, log_q, nothing, nothing, total.measured, nothing);
    std::vector<uint8_t> logical(out.logical.data, out.logical.data + total.detector);
    nb::object plan = nb::make_tuple(
        ints(out.o_op), ints(out.o_qa), ints(out.o_qb), ints(out.o_pa),
        ints(out.o_pb), ints(out.o_zf), numpy_bools(std::move(live)),
        ints(out.o_record_ops), ints(out.o_record_qudit),
        ints(out.o_record_round), ints(out.o_measurement_rows),
        ints(out.o_noise_ops));
    nb::object sums = nb::make_tuple(rows.sum_kinds, ints(out.sum_kind),
                                     ints(out.sum_offsets), ints(out.records),
                                     numpy_bools(std::move(logical)));
    return nb::make_tuple(total.record, fast, ints(out.gate_ids), plan, z_used, sums);
}

// The operations of a store with its loops written out, which this does not do, and the detectors and observables among them. False
// where the operations are 2**62 or more.
bool count_store(nb::handle store, std::array<int64_t, 3>& total) {
    check_store(store);
    StoreView view;
    if (!view.read(store.ptr())) throw nb::python_error();
    struct Open {
        int64_t end, times;
        std::array<int64_t, 3> before;
    };
    std::vector<Open> open;
    total = {};
    for (int64_t i = 0;; ++i) {
        while (!open.empty() && i >= open.back().end) {
            const Open loop = open.back();
            open.pop_back();
            const int64_t added = total[0] - loop.before[0];
            if (added && loop.times > ((int64_t{1} << 62) - loop.before[0]) / added) return false;
            for (size_t k = 0; k < 3; ++k) total[k] = loop.before[k] + (total[k] - loop.before[k]) * loop.times;
        }
        if (i >= view.count) return true;
        const StoreRow& row = view.rows[i];
        if (row.gate == kLoopGate) {
            open.push_back({i + 1 + row.body, row.param, total});
            continue;
        }
        const int64_t count = row.end - view.start(i);
        total[0] += count;
        if (row.gate == 19 || row.gate == 20) total[static_cast<size_t>(row.gate - 18)] += count;
    }
}

// The number of operations, or -1 where it is 2**62 or more.
int64_t store_length(nb::handle store) {
    std::array<int64_t, 3> total;
    return count_store(store, total) ? total[0] : -1;
}

// (operations, detectors, observables), or None where the operations are 2**62 or more.
nb::object store_counts(nb::handle store) {
    std::array<int64_t, 3> total;
    if (!count_store(store, total)) return nb::none();
    return nb::make_tuple(total[0], total[1], total[2]);
}

}  // namespace

void bind_loop_prep(nb::module_& m) {
    m.def("loop_reference_prep", &loop_reference_prep, "store"_a, "n"_a, "d"_a, "dimension"_a, "probability_mode"_a,
          "non_clifford"_a.noconvert(), "one_table"_a.noconvert(), "two_table"_a.noconvert(),
          "annotation_table"_a.noconvert(), "pauli_table"_a.noconvert(), "pauli_a"_a.noconvert(),
          "pauli_b"_a.noconvert(), "skip_code"_a, "frame_table"_a.noconvert(), "two_qudit_frame_table"_a.noconvert(),
          "table_row"_a.none(), "reuse_table_rows"_a, "sum_of"_a);
    m.def("store_length", &store_length, "store"_a);
    m.def("store_counts", &store_counts, "store"_a);
}

}  // namespace sdim_native
