// The event sampler of docs/design/noise-events.md at prime q, the native twin of sdim/_poisson_draw.py.
#pragma once

#include <nanobind/nanobind.h>

#include <atomic>
#include <cstdint>
#include <memory>
#include <mutex>
#include <vector>

#include "cpu.hpp"
#include "fork_lock.hpp"
#include "long_rows.hpp"

namespace sdim_native {

struct ModelColumnsView;

// Writes the parts of a plan that a draw reads of the blocks with an event alone.
class LaterParts {
public:
    virtual ~LaterParts() = default;
    virtual size_t blocks() const = 0;
    virtual int64_t sources(size_t block) const = 0;
    virtual void write_cells(size_t block) = 0;
    // Whether the entries of a source have a known place, so that they can be written alone.
    virtual bool fixed(size_t block) const = 0;
    // The entries of source `only` of the block, or of every source x with `made` null or made[x] = 0.
    virtual void write_entries(size_t block, int64_t only, const uint8_t* made) = 0;
};

// Writes each part of a plan once, before its first use. Any thread can call it, with or without the GIL. What it holds
// is freed when everything is written.
class BlockParts {
public:
    explicit BlockParts(std::unique_ptr<LaterParts> later)
        : later_(std::move(later)), state_(later_ ? later_->blocks() : 0) {
        if (state_.empty()) {
            later_.reset();
            done_.store(true, std::memory_order_release);
        }
    }

    // The cells of a block.
    void need_cells(int64_t block) {
        if (done_.load(std::memory_order_acquire)) {
            return;
        }
        const std::lock_guard<ForkLock> hold(lock_);
        if (later_) {
            write_cells(static_cast<size_t>(block));
        }
    }

    // The entries of n sources of a block.
    void need_entries(int64_t block, const uint32_t* source, int n) {
        if (n == 0 || done_.load(std::memory_order_acquire)) {
            return;
        }
        const std::lock_guard<ForkLock> hold(lock_);
        if (!later_) {
            return;
        }
        const auto b = static_cast<size_t>(block);
        State& s = state_[b];
        if (s.entries) {
            return;
        }
        if (!later_->fixed(b)) {
            write_entries(b);
            return;
        }
        if (s.made.empty()) {
            s.made.resize(static_cast<size_t>(later_->sources(b)));
        }
        for (int i = 0; i < n; ++i) {
            uint8_t& made = s.made[source[i]];
            if (!made) {
                later_->write_entries(b, source[i], nullptr);
                made = 1;
            }
        }
    }

    void need_all() {
        if (done_.load(std::memory_order_acquire)) {
            return;
        }
        const std::lock_guard<ForkLock> hold(lock_);
        if (!later_) {
            return;
        }
        for (size_t b = 0; b < state_.size(); ++b) {
            write_cells(b);
            write_entries(b);
        }
        later_.reset();
        state_.clear();
        done_.store(true, std::memory_order_release);
    }

private:
    struct State {
        bool cells = false, entries = false;
        std::vector<uint8_t> made;      // the sources whose entries were written alone, or empty
    };

    void write_cells(size_t b) {
        if (!state_[b].cells) {
            later_->write_cells(b);
            state_[b].cells = true;
        }
    }
    void write_entries(size_t b) {
        State& s = state_[b];
        if (!s.entries) {
            // Another thread can read the entries that were written alone, so they stay.
            later_->write_entries(b, -1, s.made.empty() ? nullptr : s.made.data());
            s.entries = true;
        }
    }

    ForkLock lock_;
    std::unique_ptr<LaterParts> later_;
    std::vector<State> state_;
    std::atomic<bool> done_{false};
};

// The arrays of sdim._poisson_build.EventPlan at q = 2, and the key of the stream.
template <class Entry>
struct EventPlan2 {
    const int64_t* blocks;  // kBlockFields for each block
    int64_t n_blocks;
    const uint64_t* cells;  // EventPlan.cells of sdim._poisson_build
    const uint64_t* counts;
    const int32_t* guide;
    const int64_t* entries;
    const Entry* entry;
    const int64_t* choice;
    const int64_t* choices;
    const uint64_t* factors;
    int64_t shots;   // of a tile, a power of two
    int64_t stride;  // bytes of a row
    uint64_t start, gamma, stream;
    const uint64_t* mean;   // the rate of each block in 3 limbs, in units of 2**-128
    // draw_few_rows asks it for each block that it reads. The callers of draw_event_rows have asked for all.
    BlockParts* parts = nullptr;
    const struct BitRows* bit_rows = nullptr;       // at q = 2, or null
};

constexpr int kBlockFields = 13;

// The arrays of sdim._poisson_build.EventPlan for a model without first-event tables, with their sizes.
struct EventArrays {
    std::vector<int64_t> blocks;    // kBlockFields for each block
    std::unique_ptr<uint64_t[]> cells;
    size_t n_cells = 0;
    std::vector<uint64_t> counts;   // these two are empty for a plan without count tables
    std::vector<int32_t> guide;
    std::vector<int64_t> short_entries;     // `entries` at q = 2
    std::unique_ptr<int64_t[]> entries;     // `entries` at q > 2
    size_t n_entries = 0;
    std::unique_ptr<uint32_t[]> entry;      // at q = 2
    std::unique_ptr<uint64_t[]> wide_entry; // at q > 2
    size_t n_entry = 0;
    std::vector<int64_t> choice;    // of each source, if there are tables
    std::vector<int64_t> choices;   // of tables that are arrays (TableArrays), with their cells behind the others
    std::vector<uint64_t> factors;
    std::unique_ptr<uint64_t[]> mean;
    std::unique_ptr<LaterParts> later;  // writes the contents of cells, entries and entry
    size_t n_blocks() const { return blocks.size() / kBlockFields; }

    // Fully expanded arrays only. A sampler still owns its counters, lazy count
    // tables and any large-batch representation it constructs.
    std::shared_ptr<const EventArrays> shared;
    const EventArrays& view() const { return shared ? *shared : *this; }
};

// The numbers that the plan of a model depends on besides its mechanisms, and the functions of sdim._poisson_build that
// the builder calls.
struct EventRules {
    int64_t q, width, shots;
    int64_t block_sources;  // the most sources of a block
    uint64_t limit;         // its largest rate in units of 2**128
    int rate_span;          // the rates of a block are at least 2**-rate_span of their sum
    int64_t class_cells;    // cells for each class of rates in a block of several, on average
    int64_t per_word;       // residues of one value word
    nanobind::handle rates, slow_counts;
    uint64_t doubt = 0;     // of exact_rate, for tests
};

// What a sdim._model_store.TableStore has besides its columns, as the tuple of its method `table_arrays`.
struct TableArrays {
    const int64_t* table = nullptr;     // of each mechanism, or -1
    const int64_t *width = nullptr, *first = nullptr, *coefficient = nullptr;
    const double* probability = nullptr;
    std::vector<size_t> start;          // of each table in `coefficient`

    // False for arrays that do not fit each other or `mechanisms` mechanisms. They belong to the tuple.
    bool read(nanobind::handle arrays, size_t mechanisms);
};

// The plan of a model from its columns and its tables, or null for a model without any. False for a model that the Python
// builder takes, or refuses.
bool plan_of_columns(const ModelColumnsView& model, const TableArrays* tables, const EventRules& rules, EventArrays& out);

// The arrays of a ModelStore for the mechanisms of a list, with 32 bits for each integer.
struct ListCopy {
    std::vector<double> probability;
    std::vector<int32_t> first, offset, target, value;
    bool ones = true;       // every coefficient is 1

    void clear() {
        probability.clear();
        target.clear();
        value.clear();
        first.assign(1, 0);
        offset.assign(1, 0);
        ones = true;
    }
    size_t bytes() const {
        return probability.capacity() * 8 + (first.capacity() + offset.capacity() + target.capacity() + value.capacity()) * 4;
    }
};

// The plan of a list of mechanisms, and a copy of it. False for a list that the Python builder takes and for one that has no
// mechanism, a table, an integer above 32 bits, or a target outside 0 .. width - 1. No sampler refuses a list that is taken.
bool plan_of_list(nanobind::handle mechanisms, nanobind::handle type, const EventRules& rules, EventArrays& out,
                  ListCopy& copy);

// An EventRows that owns these arrays.
nanobind::object make_event_rows(EventArrays&& arrays, nanobind::object slow_counts, int64_t shots, int64_t stride,
                                 uint64_t start, uint64_t gamma, uint64_t stream, uint64_t q, uint64_t nprime,
                                 int64_t per_word);

// The same at q > 2. A row has `stride` / residue_bytes(q) residues.
struct EventPlanQ : EventPlan2<uint64_t> {
    uint64_t q, nprime;  // nprime = -1 / q mod 2**32 at odd q
    int64_t per_word;    // residues of one value word
    const struct SourceGrid* grid;  // or null
    const LongRows* long_rows;      // of the rows of `entries` that have many, or null
};

// The sources of 2 to 4 rows at q > 2 a second time, as small matrices of one shape for each block. The kernel is
// faster with them, and the rows are the same.
struct SourceGrid {
    struct Block {
        // Of a source, 4, 6, 8 or 16. The free ones are other columns, with zeros. 0 if the block has no matrices.
        int32_t targets = 0;
        int32_t rows = 0;     // of a source, 2 or 4
        int64_t size = 0;     // the bytes of a source
        int64_t first = 0;    // its first byte
    };
    std::vector<Block> blocks;
    // For each source its targets in uint32, then row by row the values at them. The values are residues in uint8 for
    // q <= kSmallResidue, else in Montgomery form in uint32.
    std::vector<uint8_t> bytes;
};

// The matrices of a plan with `rows` rows in all.
SourceGrid make_grid(const EventPlanQ& plan, int64_t rows);

// The rows of a plan with `rows` rows in all that have many entries, as residues for every column. Null if there are none.
std::unique_ptr<LongRows> make_long_rows(const EventPlanQ& plan, int64_t rows);

// The same at q = 2, for the blocks whose events pick rows with a mask.
struct BitRows {
    // The first word of each block, or -1. A source has 4 rows of `words` words each, one for each bit of a mask.
    std::vector<int64_t> first;
    std::vector<uint64_t> bits;
    int64_t words = 0;
};
std::unique_ptr<BitRows> make_bit_rows(const EventPlan2<uint32_t>& plan);
std::unique_ptr<BitRows> make_bit_rows(const EventPlan2<uint64_t>& plan);

// The number of tiles from which such rows save the time that it takes to make them, INT64_MAX if there are none.
int64_t long_tiles(const EventPlanQ& plan, int64_t rows);
int64_t bit_tiles(const int64_t* blocks, int64_t n_blocks, const uint64_t* mean, int64_t shots, int64_t stride);

// The number of tiles from which the matrices save the time that it takes to make them.
int64_t grid_tiles(const EventPlanQ& plan, int64_t rows);

// The bytes of a residue in a row: 1, 2 or 4.
int residue_bytes(uint64_t q);

// Writes tiles first .. first + n - 1 to out, n * shots * stride bytes. Every instruction set gives the same
// bytes, and one without a kernel here runs the portable one. A plan with a null guide is drawn without its count tables.
// False, with nothing useful written, if such a plan needs them for a number of events.
template <class Entry>
bool draw_event_rows(const EventPlan2<Entry>& plan, int64_t first, int64_t n, uint8_t* out, Isa isa);

// Writes shots first .. first + n - 1 of a tile, the bytes that they have in draw_event_rows. It reads neither counts nor
// guide nor the columns of the blocks for them. False, with nothing useful written, if a number of events needs them.
template <class Entry>
bool draw_few_rows(const EventPlan2<Entry>& plan, int64_t tile, int64_t first, int64_t n, uint8_t* out, Isa isa);

// The same at q > 2 (poisson_rows_q.cpp).
bool draw_event_rows(const EventPlanQ& plan, int64_t first, int64_t n, uint8_t* out, Isa isa);
bool draw_few_rows(const EventPlanQ& plan, int64_t tile, int64_t first, int64_t n, uint8_t* out, Isa isa);

// The number of events of a Poisson law with this mean for the word u, if doubles settle it, else -1. It is the number of
// n with floor(2**64 P(N <= n)) <= u, as with a count table.
int64_t quick_count(double mean, uint64_t u);

// quick_count for many words of one mean. It keeps the sums that quick_count makes, so the answers are the same.
class QuickCounts {
public:
    explicit QuickCounts(double mean);
    int64_t operator()(uint64_t u) const;
    double mean() const { return mean_; }

private:
    static constexpr int kGuideBits = 8;
    double mean_, sum_ = 0.0;
    int64_t low_ = 0;                   // the count of reached_[1]
    std::vector<double> reached_;       // P(N <= n) * sum_ for n = low_ - 1, low_, ..
    std::vector<uint32_t> guide_;       // where the search for the words with these top bits begins, empty without sums
};

// Sets the count tables and the guides of the blocks, and the columns of `blocks` for them (poisson_build.cpp). `mean` is
// EventPlan2::mean. slow_counts(limbs) gives the table of a mean that this leaves to Python.
void make_counts(int64_t* blocks, size_t nb, const uint64_t* mean, int64_t shots, nanobind::handle slow_counts,
                 std::vector<uint64_t>& counts, std::vector<int32_t>& guide);

// Rows of this many bytes or more in which few values are not zero are cleared before these are written, unless they go around
// the caches. memset does not read the memory of such a row first. With AVX2 or AVX-512 only values of 8 bytes at q = 2 need that.
constexpr int64_t kClearedRow = 4096;

// Columns begin .. begin + width - 1 of n rows of `stride` bytes, as values of `item` bytes, 1, 2, 4 or 8, or packed
// with item 0 (poisson_out.cpp). out is aligned to the values. write_fence comes after the last call with `stream`.
enum class Write {
    all,     // every value
    stream,  // the same, long rows around the caches
    ones,    // only the ones, to an array of zeros. Packed rows are written in full
    clear,   // every value. Of the rows of kClearedRow bytes or more, those with few values as in `all`, and others around the caches
};
void write_columns(const uint8_t* rows, int64_t stride, int64_t n, int64_t begin, int64_t width, int item, uint8_t* out,
                   Write how, Isa isa);
void write_fence();

// Rows of up to kSharedRow bytes go around the caches many at a time, through a block of kBlock bytes that stays in L1. A
// line that two rows share would be read from memory if each wrote its part. Longer rows go one by one, and so do rows of
// whole lines above kShortRow bytes.
constexpr int64_t kSharedRow = 4096, kShortRow = 512, kBlock = 16384;
inline bool shares_lines(int64_t row_bytes, const uint8_t* out) {
    const bool apart = row_bytes > kShortRow && row_bytes % 64 == 0 && reinterpret_cast<uintptr_t>(out) % 64 == 0;
    return row_bytes <= kSharedRow && !apart;
}

// Copies n bytes around the caches, and the parts of a vector at the two ends through them. `from` and `to` have the same
// place in a line of 64 bytes, and isa is avx2 or avx512.
void stream_bytes(const uint8_t* from, uint8_t* to, int64_t n, Isa isa);

// Writes n rows of row_bytes bytes to `out` that way. write(i, count, to) writes rows i .. i + count - 1 to `to`.
template <class F>
void stream_rows(int64_t n, int64_t row_bytes, uint8_t* out, Isa isa, const F& write) {
    alignas(64) uint8_t block[kBlock + 64];
    const int64_t most = kBlock / row_bytes;
    for (int64_t i = 0; i < n; i += most) {
        const int64_t now = i + most < n ? most : n - i;
        uint8_t* const to = out + i * row_bytes;
        uint8_t* const from = block + (reinterpret_cast<uintptr_t>(to) & 63);
        write(i, now, from);
        stream_bytes(from, to, now * row_bytes, isa);
    }
}

// Columns begin .. begin + width - 1 of n rows of `stride` bytes with residues of `from` bytes, as values of `item` >= `from`
// bytes (poisson_out_q.cpp). `ones` writes every value too.
void write_residues(const uint8_t* rows, int from, int64_t stride, int64_t n, int64_t begin, int64_t width, int item,
                    uint8_t* out, Write how, Isa isa);

// Adds the class EventRows, the plan of a model at any q with its draw(first, n, out, isa) and its sample,
// which writes detectors and observables.
void bind_poisson_rows(nanobind::module_& m);

// Adds poisson_plan, the arrays of a plan from the mechanisms of a model (poisson_build.cpp).
void bind_poisson_build(nanobind::module_& m);

// Adds event_rows_of_model, the EventRows of a model in one call (poisson_new.cpp).
void bind_poisson_new(nanobind::module_& m);

// Adds the class FiredRows, the lists of fired mechanisms (poisson_fired.cpp).
void bind_poisson_fired(nanobind::module_& m);

}  // namespace sdim_native
