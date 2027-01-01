// Rows of measurement records from their relations (docs/design/measurement-records.md).
//
// RecordRows has the records of a circuit in order. A random one is a fill, and any other is a constant plus earlier records
// plus a detector, whose values come in as rows of another sampler. At composite q this can also give only a multiple of the
// record, by a divisor of q, and then a fill chooses one of the records with this multiple. The kernel turns those rows into one row for each
// detector, goes through the records with up to 512 shots at a time, and turns the records back into rows of shots.
#include "first_call_place.hpp"
#include "compile.hpp"
#include "cpu.hpp"
#include "fork_lock.hpp"
#include "frame_small.hpp"
#include "poisson_rows.hpp"
#include "record_columns.hpp"
#include "record_draw.hpp"
#include "record_plan.hpp"
#include "record_shifts.hpp"
#include "scratch_lease.hpp"
#include "sum_products.hpp"
#include "transpose_values.hpp"

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/string.h>

#include <algorithm>
#include <atomic>
#include <bit>
#include <cstdint>
#include <cstring>
#include <memory>
#include <span>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#if defined(__GNUC__) || defined(__clang__)
#define SDIM_RR_INLINE inline __attribute__((always_inline))
#if defined(__x86_64__)
#include <immintrin.h>
#define SDIM_RR_X86 1
#define SDIM_RR_TARGET(x) __attribute__((target(x)))
#endif
#else
#define SDIM_RR_INLINE __forceinline
#endif

namespace nb = nanobind;
using namespace nb::literals;

namespace sdim_native {
namespace {

constexpr int64_t kFillBlock = 1024;        // fills of one generator
constexpr int kLanes = 8;
constexpr int64_t kFewTerms = 4;            // more terms than this are added up before they are reduced
constexpr int64_t kFewestInColumns = 5;     // shots of a call from which on the noise at q = 2 comes in columns
constexpr int64_t kFewestShifted = 64;      // shots of a call from which on the records are summed by shifts
constexpr int64_t kFewestRecords = 512;     // of a plan, for the same
constexpr int64_t kPlainBytes = 1 << 20;    // values of a group of shots above this go through blocks of columns

inline uint64_t mix(uint64_t z) {
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

inline uint64_t high(uint64_t x, uint64_t y) {      // floor(x * y / 2**64) for y < 2**32
    return ((x >> 32) * y + ((x & 0xFFFFFFFFu) * y >> 32)) >> 32;
}

// `steps` steps of the generator of a pair of the stream D = 2, as in docs/design/noise-events.md.
SDIM_RR_INLINE void draw_words(uint64_t start, uint64_t gamma, uint64_t pair, int64_t steps, uint64_t* out) {
    uint64_t s[4][kLanes];
    const uint64_t first = (uint64_t{6} << 61) + 32 * pair;
    for (int lane = 0; lane < kLanes; ++lane) {
        for (int k = 0; k < 4; ++k) s[k][lane] = mix(start + (first + static_cast<uint64_t>(4 * lane + k + 1)) * gamma);
    }
    for (int64_t r = 0; r < steps; ++r) {
        uint64_t t[kLanes];
        for (int l = 0; l < kLanes; ++l) {
            const uint64_t x = s[0][l] + s[3][l];
            out[kLanes * r + l] = ((x << 23) | (x >> 41)) + s[0][l];
        }
        for (int l = 0; l < kLanes; ++l) t[l] = s[1][l] << 17;
        for (int l = 0; l < kLanes; ++l) s[2][l] ^= s[0][l];
        for (int l = 0; l < kLanes; ++l) s[3][l] ^= s[1][l];
        for (int l = 0; l < kLanes; ++l) s[1][l] ^= s[2][l];
        for (int l = 0; l < kLanes; ++l) s[0][l] ^= s[3][l];
        for (int l = 0; l < kLanes; ++l) s[2][l] ^= t[l];
        for (int l = 0; l < kLanes; ++l) s[3][l] = (s[3][l] << 45) | (s[3][l] >> 19);
    }
}

// Transposes W squares of 64 bits a side, where word i of square g is m[i * W + g].
template <int W>
SDIM_RR_INLINE void transpose_all(uint64_t* m) {
    uint64_t mask = 0x00000000FFFFFFFFull;
    for (int j = 32; j; j >>= 1, mask ^= mask << j) {
        if constexpr (W == 1) {     // the loop that compilers turn into vectors
            for (int k = 0; k < 64; k += 2 * j) {
                for (int i = k; i < k + j; ++i) {
                    const uint64_t t = ((m[i] >> j) ^ m[i + j]) & mask;
                    m[i] ^= t << j;
                    m[i + j] ^= t;
                }
            }
            continue;
        }
        for (int k = 0; k < 64; k = ((k | j) + 1) & ~j) {
            uint64_t *a = m + k * W, *b = m + (k + j) * W;
            for (int g = 0; g < W; ++g) {
                const uint64_t t = ((a[g] >> j) ^ b[g]) & mask;
                a[g] ^= t << j;
                b[g] ^= t;
            }
        }
    }
}

struct Record {
    uint32_t constant;
    uint32_t terms;         // the end of its terms
    int32_t detector;       // or -1 for a random record
    uint32_t radix;         // the values of its fill, or 1 without one
    int32_t slot;           // where its values are, or -1 for a random record that nothing reads
};

struct Term {
    uint32_t slot, factor;          // what is added is factor * record
};

struct Plan {
    int64_t q = 2, detectors = 0, fills = 0, fill_width = 1;
    // The first slots are the columns of the output, in the order of their records. The others are for records that have no
    // column and that a later one reads.
    int64_t columns = 0, slots = 0;
    std::vector<Record> records;
    std::vector<Term> terms;        // with the slots of the records they read
};

// The bytes of a value inside the kernel. A sum of two values must fit.
inline int value_bytes(int64_t q) { return q <= 128 ? 1 : q <= 1 << 15 ? 2 : 4; }

// A plan for q > 2 whose columns go out in blocks. Slot k < block is column k of the present block. A record that a later block
// reads moves to a slot of its own when its block ends, and that one is free again after its last reader. So the values that
// the kernel holds stay few on a long circuit.
struct Blocks {
    int64_t block = 0, slots = 0;           // block is a power of 2
    std::vector<Record> records;
    std::vector<Term> terms;
    std::vector<std::pair<uint32_t, uint32_t>> moves;       // from, to
    std::vector<size_t> move_ends;                          // for each block
    explicit Blocks(const Plan& plan);
};

inline int64_t columns_in_block(int64_t q) { return (1 << 10) / value_bytes(q); }

Blocks::Blocks(const Plan& plan) : block(columns_in_block(plan.q)), records(plan.records), terms(plan.terms) {
    const int64_t columns = plan.columns, slots = plan.slots;
    // The block that computes each slot, and the last one that reads it.
    std::vector<int32_t> made(static_cast<size_t>(slots), -1), last(static_cast<size_t>(slots), -1);
    int64_t column = 0;
    size_t term = 0;
    for (const Record& r : records) {
        const auto now = static_cast<int32_t>(column / block);
        for (; term < r.terms; ++term) last[terms[term].slot] = now;
        if (r.slot < 0) continue;
        made[static_cast<size_t>(r.slot)] = now;
        column += r.slot < columns;
    }
    std::vector<uint32_t> place(static_cast<size_t>(slots)), open;
    std::vector<std::vector<uint32_t>> over(static_cast<size_t>(column / block + 1));    // the places to free after a block
    auto size = static_cast<uint32_t>(block);
    const auto take = [&](int64_t slot) {
        const uint32_t at = open.empty() ? size++ : open.back();
        if (!open.empty()) open.pop_back();
        over[static_cast<size_t>(std::max(last[static_cast<size_t>(slot)], made[static_cast<size_t>(slot)]))].push_back(at);
        return at;
    };
    column = 0;
    term = 0;
    for (Record& r : records) {
        for (; term < r.terms; ++term) terms[term].slot = place[terms[term].slot];
        if (r.slot < 0) continue;
        const int64_t slot = r.slot;
        if (slot >= columns) {
            r.slot = static_cast<int32_t>(place[static_cast<size_t>(slot)] = take(slot));
            continue;
        }
        r.slot = static_cast<int32_t>(place[static_cast<size_t>(slot)] = static_cast<uint32_t>(column % block));
        if (++column % block) continue;
        const auto now = static_cast<size_t>(column / block - 1);
        for (const uint32_t at : over[now]) open.push_back(at);
        for (int64_t k = column - block; k < column; ++k) {
            if (last[static_cast<size_t>(k)] <= static_cast<int32_t>(now)) continue;
            const uint32_t to = take(k);
            moves.emplace_back(place[static_cast<size_t>(k)], to);
            place[static_cast<size_t>(k)] = to;
        }
        move_ends.push_back(moves.size());
    }
    this->slots = size;
}

// For long runs of detector[k] or detector[k] + record[k - lag] at q > 2.
// Each run fits entirely after its inputs. This also makes overlapping final vectors safe.
struct AdditionRun {
    uint32_t end, lag;
};

std::vector<AdditionRun> addition_runs(const Plan& p) {
    const uint32_t lanes = value_bytes(p.q) == 4 ? 8u : 16u;
    if (p.q <= 2 || p.columns < kFewestRecords || p.fills || p.detectors != p.columns ||
        p.slots != p.columns || p.records.size() != static_cast<size_t>(p.columns)) return {};
    std::vector<AdditionRun> runs;
    uint32_t next = 0, begin = 0;
    for (uint32_t i = 0; i < p.records.size(); ++i) {
        const Record& r = p.records[i];
        if (r.constant || r.radix != 1 || r.detector != static_cast<int32_t>(i) || r.slot != r.detector) return {};
        uint32_t lag = 0;
        if (next != r.terms) {
            const Term& t = p.terms[next++];
            if (next != r.terms || t.factor != 1 || t.slot >= i) return {};
            lag = i - t.slot;
        }
        if (!i || runs.back().lag != lag || (lag && i - begin == lag)) {
            if (i && i - begin < lanes) return {};
            begin = i;
            runs.push_back({0, lag});
        }
        runs.back().end = i + 1;
    }
    if (runs.back().end - begin < lanes) return {};
    return runs;
}

#ifdef SDIM_RR_X86
// Use sixteen lanes for 1- or 2-byte residues, eight for 4 bytes. A duplicated upper half
// on bytes lets the same loop work on runs shorter than 32 without a padded input.
template <class T>
SDIM_RR_TARGET("avx2,bmi,bmi2")
SDIM_RR_INLINE __m256i load_group(const void* p) {
    if constexpr (sizeof(T) == 1) return _mm256_broadcastsi128_si256(_mm_loadu_si128(static_cast<const __m128i*>(p)));
    else return _mm256_loadu_si256(static_cast<const __m256i*>(p));
}

// Detectors and output may overlap. Finish the whole row in the usual scratch before writing any of it.
template <class T>
SDIM_RR_TARGET("avx2,bmi,bmi2")
bool add_runs(const std::vector<AdditionRun>& runs, const uint8_t* det, T* row, int q) {
    constexpr uint32_t lanes = sizeof(T) == 4 ? 8 : 16;
    __m256i modulus;
    if constexpr (sizeof(T) == 1) modulus = _mm256_set1_epi8(static_cast<char>(q));
    else if constexpr (sizeof(T) == 2) modulus = _mm256_set1_epi16(static_cast<short>(q));
    else modulus = _mm256_set1_epi32(q);
    auto largest = _mm256_setzero_si256();
    uint32_t i = 0;
    for (const auto& run : runs) {
        for (;;) {
            // A short tail repeats the end of the preceding vector, never crossing the start of this run.
            i = std::min(i, run.end - lanes);
            auto v = load_group<T>(det + size_t{i} * sizeof(T));
            if constexpr (sizeof(T) == 1) largest = _mm256_max_epu8(largest, v);
            else if constexpr (sizeof(T) == 2) largest = _mm256_max_epu16(largest, v);
            else largest = _mm256_max_epu32(largest, v);
            if (run.lag) {
                const auto earlier = load_group<T>(row + (i - run.lag));
                if constexpr (sizeof(T) == 1) {
                    const auto sum = _mm256_add_epi8(v, earlier);
                    v = _mm256_min_epu8(sum, _mm256_sub_epi8(sum, modulus));
                } else if constexpr (sizeof(T) == 2) {
                    const auto sum = _mm256_add_epi16(v, earlier);
                    v = _mm256_min_epu16(sum, _mm256_sub_epi16(sum, modulus));
                } else {
                    const auto sum = _mm256_add_epi32(v, earlier);
                    v = _mm256_min_epu32(sum, _mm256_sub_epi32(sum, modulus));
                }
            }
            if constexpr (sizeof(T) == 1) {
                _mm_storeu_si128(reinterpret_cast<__m128i*>(row + i), _mm256_castsi256_si128(v));
            } else {
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(row + i), v);
            }
            i += lanes;
            if (i == run.end) break;
        }
    }
    // Preserve the original operations even for a supplied detector outside [0, q).
    if constexpr (sizeof(T) == 1) {
        return !_mm256_movemask_epi8(_mm256_cmpeq_epi8(_mm256_min_epu8(largest, modulus), modulus));
    } else if constexpr (sizeof(T) == 2) {
        return !_mm256_movemask_epi8(_mm256_cmpeq_epi16(_mm256_min_epu16(largest, modulus), modulus));
    } else {
        return !_mm256_movemask_epi8(_mm256_cmpeq_epi32(_mm256_min_epu32(largest, modulus), modulus));
    }
}
#endif

struct Job {
    uint64_t start, gamma;
    int64_t first, count;
    const uint8_t* det;         // rows of det_stride bytes, or null without noise
    int64_t det_stride;
    uint8_t* out;
    int item;                   // the bytes of a value, 0 for packed bits
    Write how;
    Isa isa;
    const Blocks* blocks = nullptr;
    const ShiftRows* shifts = nullptr;      // sums the records in rows, for more than 8 shots at q > 2
    const uint64_t* columns = nullptr;      // in place of `det` for up to 512 shots at q = 2: a word for up to 64 shots, else 8, column_words from detector to detector
    int64_t column_words = 0;
    const std::vector<AdditionRun>* runs = nullptr;
};

struct Scratch {
    std::vector<uint64_t> fills, records, detectors, rows, columns;
    void trim() { trim_vectors(size_t{1} << 23, fills, records, detectors, rows, columns); }
};

// The fills of `groups` groups of 64 shots: word w of fill f of group g goes to out[(f * width + w) * groups + g].
SDIM_RR_INLINE void draw_fills(const Plan& p, const Job& job, int64_t group, int64_t groups, uint64_t* out) {
    const int64_t width = p.fill_width, blocks = (p.fills + kFillBlock - 1) / kFillBlock;
    uint64_t words[kLanes * 64];
    for (int64_t g = 0; g < groups; ++g) {
        for (int64_t b = 0; b < blocks; ++b) {
            const int64_t n = std::min(kFillBlock, p.fills - b * kFillBlock) * width;
            uint64_t* to = out + b * kFillBlock * width * groups + g;
            const auto pair = static_cast<uint64_t>((group + g) * blocks + b);
            if (groups == 1) {      // whole steps, for which the array has room
                draw_words(job.start, job.gamma, pair, (n + kLanes - 1) / kLanes, to);
                continue;
            }
            // All words of the pair at once, so that the generator has no state between calls.
            std::vector<uint64_t> many;
            uint64_t* w = words;
            if (n > kLanes * 64) {
                many.resize(static_cast<size_t>(n + kLanes));
                w = many.data();
            }
            draw_words(job.start, job.gamma, pair, (n + kLanes - 1) / kLanes, w);
            for (int64_t i = 0; i < n; ++i) to[i * groups] = w[i];
        }
    }
}

constexpr int64_t kBlocks = 8;      // of 64 columns in a cache line

// Up to 8 bytes at `from`, the first ones lowest, without a call for a part of a word. And back.
SDIM_RR_INLINE uint64_t load_word(const uint8_t* from, int64_t bytes) {
    uint64_t w = 0;
    if (bytes == 8) {
        std::memcpy(&w, from, 8);
    } else {
        for (int64_t i = 0; i < bytes; ++i) w |= uint64_t{from[i]} << (8 * i);
    }
    return w;
}
SDIM_RR_INLINE void store_word(uint8_t* to, uint64_t w, int64_t bytes) {
    if (bytes == 8) {
        std::memcpy(to, &w, 8);
    } else {
        for (int64_t i = 0; i < bytes; ++i) to[i] = static_cast<uint8_t>(w >> (8 * i));
    }
}

// q = 2, for the shots of W words. All says that each record has a column, so that its slot is its number. Given says that the
// detectors come as columns.
template <int W, bool All, bool Given>
SDIM_RR_INLINE void bit_rows(const Plan& p, const Job& job, int64_t done, int64_t count, Scratch& s) {
    const int64_t n = p.columns, group = (job.first + done) / 64;
    s.fills.resize(static_cast<size_t>((p.fills + kLanes) * W));
    s.records.resize(static_cast<size_t>(p.slots * W));
    s.detectors.resize(static_cast<size_t>(2 * kBlocks * 64 * W));
    draw_fills(p, job, group, W, s.fills.data());
    uint64_t* rec = s.records.data();
    uint64_t *det = s.detectors.data(), *made = det + kBlocks * 64 * W;
    const uint8_t* rows = job.det ? job.det + done * job.det_stride : nullptr;
    const int64_t row_bytes = (n + 7) / 8;
    const bool plain = job.item == 0;
    const int64_t out_stride = plain ? row_bytes : (n + 63) / 64 * 8;
    uint8_t* out = job.out + done * row_bytes;
    if (!plain) {
        s.rows.resize(static_cast<size_t>(out_stride / 8 * count));
        out = reinterpret_cast<uint8_t*>(s.rows.data());
    }
    if (!Given && !rows) std::memset(det, 0, static_cast<size_t>(kBlocks * 64 * W) * 8);
    // The next detectors, in blocks of 64 rows of W words. The rows of the shots are far apart, so a visit takes a cache line.
    const auto load = [&](int64_t d) {
        const int64_t at = d / 8, bytes = std::min<int64_t>(8 * kBlocks, job.det_stride - at), blocks = (bytes + 7) / 8;
        if (count < 64 * W) std::memset(det, 0, static_cast<size_t>(blocks * 64 * W) * 8);
        for (int64_t i = 0; i < count; ++i) {
            const uint8_t* from = rows + i * job.det_stride + at;
            if (count <= 4) {       // few bits are set
                for (int64_t b = 0; b < blocks; ++b) {
                    for (uint64_t w = load_word(from + 8 * b, std::min<int64_t>(8, bytes - 8 * b)); w; w &= w - 1) {
                        det[(64 * b + std::countr_zero(w)) * W] |= uint64_t{1} << i;
                    }
                }
                continue;
            }
            uint64_t* to = det + i % 64 * W + i / 64;
            for (int64_t b = 0; b + 1 < blocks; ++b) std::memcpy(to + b * 64 * W, from + 8 * b, 8);
            const int64_t last = bytes - 8 * (blocks - 1);
            if (i + 8 < count) {        // the rows after it have the rest of a whole word
                uint64_t w;
                std::memcpy(&w, from + 8 * (blocks - 1), 8);
                to[(blocks - 1) * 64 * W] = w & ~uint64_t{0} >> (64 - 8 * last);
            } else {
                to[(blocks - 1) * 64 * W] = load_word(from + 8 * (blocks - 1), last);
            }
        }
        for (int64_t b = 0; count > 4 && b < blocks; ++b) transpose_all<W>(det + b * 64 * W);
    };
    const Term* term = p.terms.data();
    const uint64_t* fill = s.fills.data();
    const Record* next = p.records.data();
    for (int64_t j = 0; j < n;) {
        const int64_t begin = j, end = std::min(j + 64, n);
        while (j < end) {
            const Record& r = *next++;
            if (!All && r.slot < 0) {
                fill += W;
                continue;
            }
            const int64_t slot = All ? j : r.slot;
            j += All || slot < n;
            uint64_t v[W];
            if (r.detector < 0) {
                std::memcpy(v, fill, sizeof v);
                fill += W;
            } else {
                if constexpr (Given) {
                    std::memcpy(v, job.columns + int64_t{r.detector} * job.column_words, sizeof v);
                } else {
                    if (rows && r.detector % (64 * kBlocks) == 0) load(r.detector);
                    std::memcpy(v, det + r.detector % (64 * kBlocks) * W, sizeof v);
                }
                const uint64_t flip = uint64_t{0} - uint64_t{r.constant};
                for (int w = 0; w < W; ++w) v[w] ^= flip;
                for (const Term* last = p.terms.data() + r.terms; term != last; ++term) {
                    const uint64_t* other = rec + int64_t{term->slot} * W;
                    for (int w = 0; w < W; ++w) v[w] ^= other[w];
                }
            }
            std::memcpy(rec + slot * W, v, sizeof v);
        }
        if (count <= 4) {
            const int64_t at = begin / 8, bytes = std::min<int64_t>(8, out_stride - at);
            for (int64_t i = 0; i < count; ++i) {
                uint64_t w = 0;
                for (int64_t k = begin; k < end; ++k) w |= (rec[k * W] >> i & 1) << (k - begin);
                std::memcpy(out + i * out_stride + at, &w, static_cast<size_t>(bytes));
            }
            continue;
        }
        const int64_t b = begin / 64 % kBlocks;
        uint64_t* block = made + b * 64 * W;
        std::memcpy(block, rec + begin * W, static_cast<size_t>((end - begin) * W) * 8);
        std::memset(block + (end - begin) * W, 0, static_cast<size_t>((64 - (end - begin)) * W) * 8);
        transpose_all<W>(block);
        if (b + 1 < kBlocks && end < n) continue;
        const int64_t at = (begin / 64 - b) * 8, bytes = std::min<int64_t>(8 * kBlocks, out_stride - at);
        for (int64_t i = 0; i < count; ++i) {
            const uint64_t* from = made + i % 64 * W + i / 64;
            uint8_t* to = out + i * out_stride + at;
            for (int64_t k = 0; k < b; ++k) std::memcpy(to + 8 * k, from + k * 64 * W, 8);
            if (at == 0 && i + 8 < count) {     // what is too much belongs to the next rows, which are written later
                std::memcpy(to + 8 * b, from + b * 64 * W, 8);
            } else {
                store_word(to + 8 * b, from[b * 64 * W], bytes - 8 * b);
            }
        }
    }
    if (!plain) write_columns(out, out_stride, count, 0, n, job.item, job.out + done * n * job.item, job.how, job.isa);
}

// v = (a + b + c) % q and v = (v - b) % q for `n` values, where b or c is 0. The parts of a fixed size are what a compiler
// turns into vectors without a test of n for each one.
template <class T>
SDIM_RR_INLINE void add_values(T* v, const T* a, const T* b, T c, int64_t n, T q) {
    constexpr int64_t L = 64 / sizeof(T);
    int64_t i = 0;
    const auto part = [&](int64_t size) {
        T sum[L], less[L];
        for (int64_t k = 0; k < size; ++k) sum[k] = static_cast<T>(a[i + k] + (b ? b[i + k] : c));
        for (int64_t k = 0; k < size; ++k) less[k] = static_cast<T>(sum[k] - q);
        for (int64_t k = 0; k < size; ++k) v[i + k] = std::min(sum[k], less[k]);
    };
    for (; i + L <= n; i += L) part(L);
    if (i < n) part(n - i);
}
template <class T>
SDIM_RR_INLINE void take_values(T* v, const T* b, int64_t n, T q) {
    constexpr int64_t L = 64 / sizeof(T);
    int64_t i = 0;
    const auto part = [&](int64_t size) {
        T sum[L], more[L];
        for (int64_t k = 0; k < size; ++k) sum[k] = static_cast<T>(v[i + k] - b[i + k]);
        for (int64_t k = 0; k < size; ++k) more[k] = static_cast<T>(sum[k] + q);
        for (int64_t k = 0; k < size; ++k) v[i + k] = std::min(sum[k], more[k]);
    };
    for (; i + L <= n; i += L) part(L);
    if (i < n) part(n - i);
}

#ifdef SDIM_RR_X86
// Each lane holds sixteen columns. Interleave pairs of rows, then groups
// of four, eight and sixteen, without moving values between lanes.
template <int Width>
SDIM_RR_TARGET("avx2")
SDIM_RR_INLINE void interleave_rows(const __m256i* from, __m256i* to) {
    for (int k = 0; k < 8; ++k) {
        const int i = (k / Width) * (2 * Width) + (k % Width);
        const auto a = from[i], b = from[i + Width];
        if constexpr (Width == 1) {
            to[2*k] = _mm256_unpacklo_epi8(a, b);
            to[2*k+1] = _mm256_unpackhi_epi8(a, b);
        } else if constexpr (Width == 2) {
            to[2*k] = _mm256_unpacklo_epi16(a, b);
            to[2*k+1] = _mm256_unpackhi_epi16(a, b);
        } else if constexpr (Width == 4) {
            to[2*k] = _mm256_unpacklo_epi32(a, b);
            to[2*k+1] = _mm256_unpackhi_epi32(a, b);
        } else {
            to[2*k] = _mm256_unpacklo_epi64(a, b);
            to[2*k+1] = _mm256_unpackhi_epi64(a, b);
        }
    }
}

// Only between separate arrays. A short edge repeats the last full
// tile, so neither the last shot nor the last column needs padding.
SDIM_RR_TARGET("avx2")
void transpose_bytes(const uint8_t* from, int64_t fs, int64_t n, int64_t w, uint8_t* to, int64_t ts) {
    for (int64_t j = 0; j < w; j += 32) {
        j = std::min(j, w - 32);
        for (int64_t i = 0; i < n; i += 16) {
            i = std::min(i, n - 16);
            __m256i a[16], b[16];
            for (int k = 0; k < 16; ++k) {
                a[k] = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(from + (i + k) * fs + j));
            }
            interleave_rows<1>(a, b);
            interleave_rows<2>(b, a);
            interleave_rows<4>(a, b);
            interleave_rows<8>(b, a);
            for (int k = 0; k < 16; ++k) {
                auto* p = to + (j + k) * ts + i;
                _mm_storeu_si128(reinterpret_cast<__m128i*>(p), _mm256_castsi256_si128(a[k]));
                _mm_storeu_si128(reinterpret_cast<__m128i*>(p + 16 * ts), _mm256_extracti128_si256(a[k], 1));
            }
        }
    }
}
#endif

template <class T>
SDIM_RR_INLINE void turn_values(const T* from, int64_t fs, int64_t n, int64_t w, T* to, int64_t ts, [[maybe_unused]] Isa isa) {
#ifdef SDIM_RR_X86
    if constexpr (std::is_same_v<T, uint8_t>) {
        if (isa == Isa::avx2 && n >= 16 && w >= 32) {
            transpose_bytes(from, fs, n, w, to, ts);
            return;
        }
    }
#endif
    transpose_rows(from, fs, n, w, to, ts);
}


// q > 2, for the shots of `groups` groups of 64. Up to 8 shots take kColumns columns, 1 or 8, in place of the 64 of a group. The
// first 8 values of a fill are those of the first step of its generators, whatever the others are.
// More shots of a long circuit take their detectors and write their columns in blocks (Blocks), so that the values stay in the
// cache. Relations read the detectors in order.
template <class T, int64_t kColumns, bool kBlocks>
SDIM_RR_INLINE void value_rows(const Plan& p, const Job& job, int64_t done, int64_t count, int64_t groups, Scratch& s) {
    const Blocks* const blocks = job.blocks;
    const std::vector<Record>& records = kBlocks ? blocks->records : p.records;
    const std::vector<Term>& terms = kBlocks ? blocks->terms : p.terms;
    constexpr int64_t kSlack = 8 / sizeof(T);
    const int64_t n = p.columns, S = kColumns ? kColumns : 64 * groups, width = p.fill_width;
    const auto q = static_cast<T>(p.q);
    const auto wide = static_cast<uint64_t>(p.q);
    const auto words = [](int64_t values) { return static_cast<size_t>((values + kSlack - 1) / kSlack); };
    s.fills.resize(static_cast<size_t>((p.fills * width + kLanes) * groups));
    s.records.resize(words((kBlocks ? blocks->slots : p.slots) * S));
    // Without blocks, everything is in one.
    const int64_t block = kBlocks ? blocks->block : std::max(n, p.detectors), inside = block - 1;
    s.detectors.resize(words(std::min(std::max<int64_t>(p.detectors, 1), block) * S));
    draw_fills(p, job, (job.first + done) / 64, groups, s.fills.data());
    auto* rec = reinterpret_cast<T*>(s.records.data());
    auto* det = reinterpret_cast<T*>(s.detectors.data());
    const auto* given = reinterpret_cast<const T*>(job.det + (job.det ? done * job.det_stride : 0));
    const int64_t given_stride = job.det_stride / static_cast<int64_t>(sizeof(T)), item = job.item;
    // T holds the sum of two values, which can need more bytes than a value of the output. write_residues takes no such output.
    const bool stream = job.how == Write::stream && item >= static_cast<int64_t>(sizeof(T));
    const bool direct = !stream && item == static_cast<int64_t>(sizeof(T));
    if (!direct) s.rows.resize(words(std::min(n, block) * (stream ? 64 : count)));
    auto* rows = reinterpret_cast<T*>(s.rows.data());
    // Writes the columns from `begin` up to `end`.
    const auto write = [&](int64_t begin, int64_t end) {
        const int64_t w = end - begin;
        const T* from = rec;
        if (direct && S == 1) {
            std::memcpy(reinterpret_cast<T*>(job.out) + done * n + begin, from, static_cast<size_t>(w) * sizeof(T));
            return;
        }
        if (direct) {
            turn_values(from, S, w, count, reinterpret_cast<T*>(job.out) + done * n + begin, n, job.isa);
            return;
        }
        if (stream) {
            // A transposition into the output would read each of its lines from memory first.
            constexpr auto size = static_cast<int64_t>(sizeof(T));
            for (int64_t at = 0; at < count; at += 64) {
                const int64_t now = std::min<int64_t>(count - at, 64);
                turn_values(from + at, S, w, now, rows, w, job.isa);
                for (int64_t i = 0; i < now; ++i) {
                    write_residues(reinterpret_cast<const uint8_t*>(rows + i * w), static_cast<int>(size), w * size, 1, 0, w, job.item,
                                   job.out + ((done + at + i) * n + begin) * item, job.how, job.isa);
                }
            }
            return;
        }
        turn_values(from, S, w, count, rows, w, job.isa);
        const auto widen = [&](auto* to) {
            for (int64_t i = 0; i < count; ++i) {
                for (int64_t k = 0; k < w; ++k) {
                    to[(done + i) * n + begin + k] = static_cast<std::remove_pointer_t<decltype(to)>>(rows[i * w + k]);
                }
            }
        };
        switch (job.item) {
            case 1: widen(reinterpret_cast<uint8_t*>(job.out)); break;
            case 2: widen(reinterpret_cast<uint16_t*>(job.out)); break;
            case 4: widen(reinterpret_cast<uint32_t*>(job.out)); break;
            default: widen(reinterpret_cast<uint64_t*>(job.out)); break;
        }
    };
    int64_t column = 0;
    uint64_t* fill = s.fills.data();
    const Term* term = terms.data();
    // Ends the block of the last column.
    const auto next_block = [&] {
        write(column - block, column);
        const auto b = static_cast<size_t>(column / block);
        for (size_t m = b == 1 ? 0 : blocks->move_ends[b - 2]; m < blocks->move_ends[b - 1]; ++m) {
            std::memcpy(rec + blocks->moves[m].second * S, rec + blocks->moves[m].first * S, static_cast<size_t>(S) * sizeof(T));
        }
    };
    bool full = false;
    for (const Record& r : records) {
        if (kBlocks && full) {
            next_block();
            full = false;
        }
        if (r.slot < 0) {
            fill += width * groups;
            continue;
        }
        if (kBlocks && r.slot < block) full = (++column & inside) == 0;
        T* v = rec + int64_t{r.slot} * S;
        if (r.detector < 0) {
            if constexpr (kColumns != 0) {
                for (int64_t i = 0; i < kColumns; ++i) v[i] = static_cast<T>(high(fill[i], wide));
                fill += width;
                continue;
            }
            for (int64_t g = 0; g < groups; ++g) {
                for (int64_t i = 0; i < 64; i += width) {
                    for (int64_t w = 0; w < width; ++w) {
                        uint64_t& x = fill[w * groups + g];
                        v[64 * g + i + w] = static_cast<T>(high(x, wide));
                        x *= wide;
                    }
                }
            }
            fill += width * groups;
            continue;
        }
        const auto c = static_cast<T>(r.constant);
        if (job.det) {
            const T* d;
            if constexpr (kColumns == 1) {
                d = given + r.detector;         // the row is the column
            } else {
                const int64_t at = kBlocks ? r.detector & inside : r.detector;
                if (at == 0) turn_values(given + r.detector, given_stride, count, std::min(block, p.detectors - r.detector), det, S, job.isa);
                d = det + at * S;
            }
            if constexpr (kColumns != 0) {
                for (int64_t i = 0; i < kColumns; ++i) {
                    const T sum = static_cast<T>(d[i] + c);
                    v[i] = std::min(sum, static_cast<T>(sum - q));
                }
            } else {
                add_values<T>(v, d, nullptr, c, S, q);
            }
        } else {
            std::fill_n(v, S, c);
        }
        const Term* const last = terms.data() + r.terms;
        if (last - term > kFewTerms || std::any_of(term, last, [&](const Term& t) { return t.factor != 1 && t.factor != wide - 1; })) {
            sum_products<kColumns ? kColumns : 64>(v, term, last, S, wide, [&](const Term& t) { return rec + int64_t{t.slot} * S; },
                                                   [](const Term& t) { return t.factor; }, job.isa);
            term = last;
        }
        for (; term != last; ++term) {
            const T* other = rec + int64_t{term->slot} * S;
            if (term->factor == 1) {
                if constexpr (kColumns != 0) {
                    for (int64_t i = 0; i < kColumns; ++i) {
                        const T sum = static_cast<T>(v[i] + other[i]);
                        v[i] = std::min(sum, static_cast<T>(sum - q));
                    }
                } else {
                    add_values<T>(v, v, other, T{0}, S, q);
                }
            } else {
                if constexpr (kColumns != 0) {
                    for (int64_t i = 0; i < kColumns; ++i) {
                        const T sum = static_cast<T>(v[i] - other[i]);
                        v[i] = std::min(sum, static_cast<T>(sum + q));
                    }
                } else {
                    take_values(v, other, S, q);
                }
            }
        }
        if (r.radix > 1) {
            // v is a multiple of the radix, so the nearest integer to the product is the quotient.
            using Real = std::conditional_t<sizeof(T) < 4, float, double>;
            const Real part = Real{1} / static_cast<Real>(r.radix);
            for (int64_t i = 0; i < S; ++i) v[i] = static_cast<T>(static_cast<int32_t>(static_cast<Real>(v[i]) * part + Real{0.5}));
            const uint64_t step = wide / r.radix, values = r.radix;
            if constexpr (kColumns != 0) {
                for (int64_t i = 0; i < kColumns; ++i) v[i] = static_cast<T>(v[i] + step * high(fill[i], values));
                fill += width;
                continue;
            }
            for (int64_t g = 0; g < groups; ++g) {
                for (int64_t i = 0; i < 64; i += width) {
                    for (int64_t w = 0; w < width; ++w) {
                        uint64_t& x = fill[w * groups + g];
                        T& to = v[64 * g + i + w];
                        to = static_cast<T>(to + step * high(x, values));
                        x *= values;
                    }
                }
            }
            fill += width * groups;
        }
    }
    if (kBlocks && full) {
        next_block();
    } else {
        write(kBlocks ? column & ~inside : 0, n);
    }
}

// q > 2, by the shifts of record_shifts.hpp, for up to 64 shots.
template <class T>
SDIM_RR_INLINE void shifted_rows(const Plan& p, const Job& job, int64_t done, int64_t count, Scratch& s) {
    const ShiftRows& shifts = *job.shifts;
    constexpr auto size = static_cast<int64_t>(sizeof(T));
    const auto words = [](int64_t values) { return static_cast<size_t>((values * size + 7) / 8); };
    const int64_t n = p.columns, width = p.fill_width, before = shifts.lanes(), stride = shifts.fill_width();
    const auto wide = static_cast<uint64_t>(p.q);
    // The random values as those of value_rows, a column for each record that has them, and then as rows.
    s.fills.resize(static_cast<size_t>(p.fills * width + kLanes));
    s.records.resize(words(p.fills * 64));
    s.rows.resize(words(stride * 64 + shifts.room()));
    draw_fills(p, job, (job.first + done) / 64, 1, s.fills.data());
    auto* columns = reinterpret_cast<T*>(s.records.data());
    auto* fills = reinterpret_cast<T*>(s.rows.data());
    T* const room = fills + stride * 64;
    for (int64_t f = 0; f < p.fills; ++f) {
        uint64_t* const own = s.fills.data() + f * width;
        for (int64_t i = 0; i < 64; i += width) {
            for (int64_t w = 0; w < width; ++w) {
                columns[f * 64 + i + w] = static_cast<T>(high(own[w], wide));
                own[w] *= wide;
            }
        }
    }
    transpose_rows(columns, 64, p.fills, count, fills + before, stride);
    const bool stream = job.how == Write::stream && job.item >= size;
    for (int64_t i = 0; i < count; ++i) {
        const T* det = job.det ? reinterpret_cast<const T*>(job.det + (done + i) * job.det_stride) : nullptr;
        const T* row = nullptr;
#ifdef SDIM_RR_X86
        if (job.runs && det && add_runs(*job.runs, reinterpret_cast<const uint8_t*>(det), room, static_cast<int>(p.q))) {
            row = room;
        }
#endif
        if (!row) row = shifts.run(det, fills + before + i * stride, room);
        uint8_t* const out = job.out + (done + i) * n * job.item;
        const auto widen = [&](auto* to) {
            for (int64_t k = 0; k < n; ++k) to[k] = static_cast<std::remove_pointer_t<decltype(to)>>(row[k]);
        };
        if (stream) {
            write_residues(reinterpret_cast<const uint8_t*>(row), static_cast<int>(size), n * size, 1, 0, n, job.item, out, job.how, job.isa);
        } else if (job.item == size) {
            std::memcpy(out, row, static_cast<size_t>(n * size));
        } else {
            switch (job.item) {
                case 1: widen(out); break;
                case 2: widen(reinterpret_cast<uint16_t*>(out)); break;
                case 4: widen(reinterpret_cast<uint32_t*>(out)); break;
                default: widen(reinterpret_cast<uint64_t*>(out)); break;
            }
        }
    }
}

SDIM_RR_INLINE void all_rows(const Plan& p, const Job& job, Scratch& s) {
    for (int64_t done = 0; done < job.count;) {
        const int64_t left = job.count - done;
        const int64_t now = std::min<int64_t>(left, p.q == 2 ? 512 : 256);
        if (p.q == 2) {
            const bool all = p.columns == static_cast<int64_t>(p.records.size());
            const auto rows = [&]<bool Given>(std::bool_constant<Given>) {
                if (now <= 64) {
                    all ? bit_rows<1, true, Given>(p, job, done, now, s) : bit_rows<1, false, Given>(p, job, done, now, s);
                } else {
                    all ? bit_rows<8, true, Given>(p, job, done, now, s) : bit_rows<8, false, Given>(p, job, done, now, s);
                }
            };
            job.columns ? rows(std::true_type{}) : rows(std::false_type{});
        } else {
            const auto rows = [&]<class T>(T) {
                if (job.shifts) {
                    for (int64_t at = 0; at < now; at += 64) shifted_rows<T>(p, job, done + at, std::min<int64_t>(now - at, 64), s);
                    return;
                }
                if (now == 1) {
                    value_rows<T, 1, false>(p, job, done, now, 1, s);
                } else if (now <= 8) {
                    value_rows<T, 8, false>(p, job, done, now, 1, s);
                } else {
                    const int64_t groups = (now + 63) / 64;
                    job.blocks ? value_rows<T, 0, true>(p, job, done, now, groups, s) : value_rows<T, 0, false>(p, job, done, now, groups, s);
                }
            };
            switch (value_bytes(p.q)) {
                case 1: rows(uint8_t{}); break;
                case 2: rows(uint16_t{}); break;
                default: rows(uint32_t{}); break;
            }
        }
        done += now;
    }
}

void rows_plain(const Plan& p, const Job& job, Scratch& s) { all_rows(p, job, s); }

#ifdef SDIM_RR_X86
SDIM_RR_TARGET("avx2,bmi,bmi2")
void rows_avx2(const Plan& p, const Job& job, Scratch& s) { all_rows(p, job, s); }

SDIM_RR_TARGET("avx512f,avx512bw,avx512dq,avx512vl,avx2,bmi,bmi2,prefer-vector-width=512")
void rows_avx512(const Plan& p, const Job& job, Scratch& s) { all_rows(p, job, s); }
#endif

using I64 = nb::ndarray<const int64_t, nb::ndim<1>, nb::c_contig, nb::device::cpu>;

}  // namespace

class RecordRows {
public:
    // The relations are columns (ends, rows, factors) as record_relations gives them, with the constant of each. The factor of the
    // record itself is a divisor of q, and the rest of the relation is a multiple of it in every shot. `slots` has
    // the slot of each record, -1 for a random one that has none and -2 for a fixed one that is left out with its relation.
    // The slots below `columns` are those of the output, in order. None is for a column of each record.
    RecordRows(int64_t q, int64_t records, int64_t fill_width, I64 ends, I64 rows, I64 factors, I64 constants, nb::object slots,
               int64_t columns) {
        I64 given;
        const bool some = !slots.is_none();
        if (some && (!nb::try_cast(slots, given) || static_cast<int64_t>(given.shape(0)) != records)) throw invalid();
        const auto all = [](const I64& a) { return std::span<const int64_t>(a.data(), a.shape(0)); };
        fill(q, records, fill_width, all(ends), all(rows), all(factors), all(constants), some ? given.data() : nullptr, columns);
    }
    // The slots are those of the relations, or a column for each record if there are none. This needs no GIL.
    RecordRows(int64_t q, int64_t records, int64_t fill_width, const Relations& relations, const RecordSlots& slots = {}) {
        slots.all() ? fill_known(q, records, fill_width, relations, records, records, [](int32_t r) { return r; })
                    : fill_known(q, records, fill_width, relations, slots.columns, slots.count, [of = slots.of.data()](int32_t r) { return of[r]; });
    }

    // Those that the constructor above got without slots.
    Relations relations() const {
        Relations out;
        uint32_t t = 0;
        for (const Record& r : plan_.records) {
            if (r.detector >= 0) {
                for (; t < r.terms; ++t) out.terms.push_back({static_cast<int32_t>(plan_.terms[t].slot), static_cast<int32_t>(plan_.q - plan_.terms[t].factor)});
                out.terms.push_back({r.slot, 1});
                out.ends.push_back(static_cast<int64_t>(out.terms.size()));
                out.constants.push_back(r.constant);
            }
        }
        return out;
    }

private:
    // For relations that are right, from the search.
    template <class Slot>
    void fill_known(int64_t q, int64_t records, int64_t fill_width, const Relations& relations, int64_t columns, int64_t slots, Slot slot) {
        const size_t n = relations.constants.size();
        plan_.q = q;
        plan_.fill_width = fill_width;
        plan_.detectors = static_cast<int64_t>(n);
        plan_.columns = columns;
        plan_.slots = slots;
        plan_.records.resize(static_cast<size_t>(records));
        plan_.terms.resize(relations.terms.size() - n);      // without the leading ones
        Record* record = plan_.records.data();
        Term* to = plan_.terms.data();
        const sum_texts::Term* from = relations.terms.data();
        int32_t next = 0;
        uint32_t end = 0;
        const auto random_to = [&](int32_t stop) {
            for (; next < stop; ++next) {
                const int32_t at = slot(next);
                if (at != RecordSlots::kLeftOut) *record++ = {0, end, -1, static_cast<uint32_t>(q), at};
            }
        };
        for (size_t i = 0; i < n; ++i) {
            const sum_texts::Term* const lead = relations.terms.data() + relations.ends[i + 1] - 1;
            random_to(lead->row);
            for (; from < lead; ++from) *to++ = {static_cast<uint32_t>(slot(from->row)), static_cast<uint32_t>(q - from->coef)};
            ++from;
            end = static_cast<uint32_t>(to - plan_.terms.data());
            *record++ = {relations.constants[i], end, static_cast<int32_t>(i), 1, slot(next++)};
        }
        random_to(static_cast<int32_t>(records));
        plan_.records.resize(static_cast<size_t>(record - plan_.records.data()));
        plan_.fills = static_cast<int64_t>(plan_.records.size() - n);
    }

    using Numbers = std::span<const int64_t>;
    static nb::builtin_exception invalid() { return nb::value_error("RecordRows: the relations are not valid"); }
    void fill(int64_t q, int64_t records, int64_t fill_width, Numbers ends, Numbers rows, Numbers factors, Numbers constants,
              const int64_t* slot_of, int64_t columns) {
        const auto inside = [](int64_t v, int64_t end) { return v >= 0 && v < end; };
        const size_t n = constants.size(), terms = rows.size();
        bool good = q >= 2 && q < int64_t{1} << 31 && inside(records, int64_t{1} << 31) && ends.size() == n + 1 &&
                    factors.size() == terms && terms < size_t{1} << 32 && ends.data()[0] == 0 &&
                    static_cast<size_t>(ends.data()[n]) == terms && (fill_width == 1) == (q == 2) &&
                    (q == 2 || (fill_width >= 8 && fill_width <= 64 && std::has_single_bit(static_cast<uint64_t>(fill_width))));
        plan_.q = q;
        plan_.fill_width = fill_width;
        plan_.detectors = static_cast<int64_t>(n);
        plan_.columns = slot_of ? columns : records;
        const auto slot = [&](int64_t r) { return slot_of ? slot_of[r] : r; };
        // Each slot once, and those of the columns in the order of the records.
        int64_t column = 0;
        std::vector<uint8_t> taken;
        if (good && slot_of) {
            for (int64_t r = 0; r < records; ++r) plan_.slots += slot(r) >= 0;
            taken.assign(static_cast<size_t>(plan_.slots), 0);
            for (int64_t r = 0; good && r < records; ++r) {
                const int64_t at = slot(r);
                good = at >= -2 && at < plan_.slots && (at < 0 || !taken[static_cast<size_t>(at)]);
                if (!good || at < 0) continue;
                taken[static_cast<size_t>(at)] = 1;
                if (at < columns) good = at == column++;
            }
            good = good && column == columns;
        } else {
            plan_.slots = records;
        }
        if (good) {
            plan_.terms.reserve(terms - std::min(terms, n));      // without the leading ones
            plan_.records.reserve(static_cast<size_t>(records));
        }
        int64_t next = 0;
        const auto random_to = [&](int64_t end) {
            for (; next < end; ++next) {
                if (slot(next) == -2) continue;
                ++plan_.fills;
                plan_.records.push_back({0, static_cast<uint32_t>(plan_.terms.size()), -1, static_cast<uint32_t>(q),
                                         static_cast<int32_t>(slot(next))});
            }
        };
        for (size_t i = 0; good && i < n; ++i) {
            const int64_t from = ends.data()[i], to = ends.data()[i + 1];
            good = from < to && to <= static_cast<int64_t>(terms) && inside(constants.data()[i], q);
            if (!good) break;
            const int64_t lead = rows.data()[to - 1];
            const int64_t radix = factors.data()[to - 1];
            good = lead >= next && lead < records && radix >= 1 && radix < q && q % radix == 0 && slot(lead) >= 0;
            for (int64_t t = from; good && t < to; ++t) {
                good = inside(rows.data()[t], t + 1 < to ? lead : records) && inside(factors.data()[t], q) && slot(rows.data()[t]) >= 0;
            }
            if (!good) break;
            random_to(lead);
            for (int64_t t = from; t + 1 < to; ++t) {
                const int64_t f = factors.data()[t];
                if (f) plan_.terms.push_back({static_cast<uint32_t>(slot(rows.data()[t])), static_cast<uint32_t>(q - f)});
            }
            plan_.records.push_back({static_cast<uint32_t>(constants.data()[i]), static_cast<uint32_t>(plan_.terms.size()),
                                     static_cast<int32_t>(i), static_cast<uint32_t>(radix), static_cast<int32_t>(slot(lead))});
            plan_.fills += radix > 1;
            ++next;
        }
        if (!good) throw invalid();
        random_to(records);
    }

public:
    // The shots first .. first + count - 1 of the stream of a key, to the first rows of out. `det` has the detectors of these
    // shots as FrameForward.sample writes them, packed at q = 2 and else in values of value_bytes() bytes, or is None if they
    // are all 0. first is a multiple of 64.
    // With `noise`, a FrameForward for these detectors, from its table with `from_table`, it draws them itself in place of `det`. It
    // returns False and writes nothing if that is not the way for these shots.
    bool sample(uint64_t start, uint64_t gamma, int64_t first, int64_t count, nb::handle det, nb::handle out, bool packed,
                const std::string& isa_text, bool stream, nb::handle noise, bool from_table) const {
        Isa isa;
        const int64_t n = plan_.columns, q = plan_.q;
        if (!isa_from_name(isa_text, isa) || !isa_supported(isa) || first < 0 || first % 64 || count < 0 || (packed && q != 2)) {
            throw nb::value_error("RecordRows: the arguments of a draw are not valid");
        }
        struct Views {
            Py_buffer all[2];
            int held = 0;
            ~Views() {
                while (held) PyBuffer_Release(&all[--held]);
            }
            Py_buffer& open(nb::handle array, int flags) {
                if (PyObject_GetBuffer(array.ptr(), &all[held], flags | PyBUF_C_CONTIGUOUS) != 0) throw nb::python_error();
                return all[held++];
            }
        } views;
        const Py_buffer& to = views.open(out, PyBUF_WRITABLE);
        const auto item = static_cast<int>(to.itemsize);
        bool good = to.ndim == 2 && to.shape[0] >= count && to.shape[1] == (packed ? (n + 7) / 8 : n) &&
                    (packed ? item == 1 : item == 1 || item == 2 || item == 4 || item == 8);
        Job job{start, gamma, first, count, nullptr, 0, static_cast<uint8_t*>(to.buf), packed ? 0 : item,
                stream ? Write::stream : Write::all, isa};
        if (!det.is_none()) {
            const Py_buffer& from = views.open(det, PyBUF_SIMPLE);
            const int bytes = q == 2 ? 1 : value_bytes(q);
            good = good && from.ndim == 2 && from.itemsize == bytes && from.shape[0] >= count &&
                   from.shape[1] == (q == 2 ? (plan_.detectors + 7) / 8 : plan_.detectors);
            job.det = static_cast<const uint8_t*>(from.buf);
            if (good) job.det_stride = from.shape[1] * bytes;
            if (plan_.detectors == 0) job.det = nullptr;
        }
        const SmallFrame* const source = noise.is_none() ? nullptr : small_frame_of(noise);
        if (!noise.is_none() && (!source || !det.is_none())) good = false;
        if (!good) throw nb::value_error("RecordRows: an array has the wrong shape or type");
        if (source) return draw_columns(job, *source, from_table);
        draw(job);
        return true;
    }

    RecordSizes sizes() const {
        const int item = plan_.q == 2 ? 0 : value_bytes(plan_.q);
        return {plan_.q, plan_.columns, plan_.detectors, item ? plan_.detectors * item : (plan_.detectors + 7) / 8, item};
    }

    // The arrays of the job have to be right.
    void draw(Job& job) const {
        const int64_t count = job.count, q = plan_.q;
        if (count == 0 || plan_.columns == 0) return;
        nb::gil_scoped_release unlocked;
#ifdef SDIM_RR_X86
        const Isa kernel = x86_bmi_kernel(isa_name(job.isa), x86_words());
#else
        const Isa kernel = Isa::scalar;
#endif
        job.shifts = q == 2 || count < kFewestShifted ? nullptr : shifts_for(kernel);
        // Only the automatically chosen AVX2 reader has addition runs.
        // shifts_for has finished initializing it before we inspect that data.
        job.runs = job.shifts && kernel == Isa::avx2 && way_.load(std::memory_order_relaxed) < 0 && !shifts_[0].runs.empty()
                       ? &shifts_[0].runs : nullptr;
        if (!job.shifts && q != 2 && count > 8 && plan_.slots * std::min<int64_t>((count + 63) / 64, 4) * 64 * value_bytes(q) > kPlainBytes) {
            made_.call([this] { blocks_ = std::make_unique<const Blocks>(plan_); });
            job.blocks = blocks_.get();
        }
        ScratchLease<Scratch> scratch;
        write_rows(job, kernel, *scratch);
        if (job.how == Write::stream) write_fence();
    }

    // The same with the detectors that `noise` draws. At q = 2 they come as columns, so that nothing turns them into rows and back.
    // False if that is not the way for these shots, before anything is written.
    bool draw_columns(const Job& job, const SmallFrame& noise, bool from_table) const {
        const int64_t block = noise.column_words(from_table), row = job.item ? plan_.columns * job.item : (plan_.columns + 7) / 8;
        int64_t detectors, observables, q;
        if (plan_.q != 2 || !block || job.count < kFewestInColumns || job.first % (64 * block) || plan_.columns == 0 ||
            !noise.sizes(detectors, observables, q) || detectors != plan_.detectors) {
            return false;
        }
#ifdef SDIM_RR_X86
        const Isa kernel = x86_bmi_kernel(isa_name(job.isa), x86_words());
#else
        const Isa kernel = Isa::scalar;
#endif
        ScratchLease<Scratch> scratch;
        // bit_rows reads 1 word of a column for up to 64 shots and 8 for more. A table fills whole blocks.
        const int64_t words = from_table || job.count > 512 ? block : job.count > 64 ? 8 : 1;
        scratch->columns.resize(static_cast<size_t>(detectors * words));
        Job part = job;
        part.det = nullptr;
        part.column_words = words;
        noise.draw_columns(job.start, job.gamma, job.first, job.count, scratch->columns.data(), words, job.isa, from_table, [&](int64_t done, int64_t now) {
            for (int64_t at = 0; at < now; at += 512) {
                part.first = job.first + done + at;
                part.count = std::min<int64_t>(now - at, 512);
                part.columns = scratch->columns.data() + at / 64;
                part.out = job.out + (done + at) * row;
                write_rows(part, kernel, *scratch);
            }
        });
        if (job.how == Write::stream) write_fence();
        return true;
    }

    int64_t fills() const { return plan_.fills; }
    int64_t detectors() const { return plan_.detectors; }
    int bytes() const { return plan_.q == 2 ? 1 : value_bytes(plan_.q); }

    // For the tests: 1 takes shifts wherever they can be taken, 0 never, and -1 is the own choice.
    void choose_shifts(int way) { way_.store(way, std::memory_order_relaxed); }
    // Whether a call of many shots takes them.
    bool shifted(const std::string& isa_text) const {
        Isa isa;
        if (!isa_from_name(isa_text, isa)) throw nb::value_error("RecordRows: unknown instruction set");
        return plan_.q != 2 && shifts_for(x86_bmi_kernel(isa_name(isa), x86_words())) != nullptr;
    }

private:
    void write_rows(const Job& job, [[maybe_unused]] Isa kernel, Scratch& scratch) const {
#ifdef SDIM_RR_X86
        // The AVX2 kernel uses BMI1 and BMI2, which the avx2 level does not promise.
        if (kernel == Isa::avx512) {
            rows_avx512(plan_, job, scratch);
        } else if (kernel == Isa::avx2) {
            rows_avx2(plan_, job, scratch);
        } else
#endif
        {
            rows_plain(plan_, job, scratch);
        }
    }

    const ShiftRows* shifts_for(Isa kernel) const {
        const int way = way_.load(std::memory_order_relaxed);
        const auto records = static_cast<int64_t>(plan_.records.size());
        const int item = value_bytes(plan_.q);
        const bool wide = kernel == Isa::avx512;
        const int64_t lanes = (wide ? 64 : 32) / item;
        if (way == 0 || (!wide && kernel != Isa::avx2) || plan_.columns != records || plan_.slots != records || plan_.detectors < lanes ||
            (way < 0 && records < kFewestRecords)) {
            return nullptr;
        }
        Shifts& own = shifts_[wide];
        own.made.call([&] {
            std::vector<ShiftRows::Record> all;
            all.reserve(plan_.records.size());
            for (const Record& r : plan_.records) {
                if (r.slot < 0 || (r.detector >= 0 && r.radix != 1)) return;
                all.push_back({r.constant, r.terms, r.detector});
            }
            std::vector<ShiftRows::Term> terms;
            terms.reserve(plan_.terms.size());
            for (const Term& t : plan_.terms) terms.push_back({t.slot, t.factor});
            own.rows = std::make_unique<const ShiftRows>(plan_.q, plan_.detectors, item, kernel, all, terms);
            if (!wide && own.rows->worth()) own.runs = addition_runs(plan_);
        });
        return own.rows && (way > 0 || own.rows->worth()) ? own.rows.get() : nullptr;
    }

    Plan plan_;
    struct Shifts {
        sdim_native::Once<> made;
        std::unique_ptr<const ShiftRows> rows;
        std::vector<AdditionRun> runs;
    };
    mutable Shifts shifts_[2];      // for avx2 and avx512
    std::atomic<int> way_{-1};
    // Made by the first call that takes blocks.
    mutable sdim_native::Once<> made_;
    mutable std::unique_ptr<const Blocks> blocks_;
};

void FreeRows::operator()(RecordRows* rows) const { delete rows; }
SDIM_FIRST_CALL RowsPointer make_record_rows(int64_t q, int64_t records, int64_t fill_width, const Relations& relations) {
    return RowsPointer(new RecordRows(q, records, fill_width, relations));
}
SDIM_FIRST_CALL RowsPointer make_record_rows(int64_t q, int64_t records, int64_t fill_width, const Relations& kept, const RecordSlots& slots) {
    return RowsPointer(new RecordRows(q, records, fill_width, kept, slots));
}
SDIM_FIRST_CALL bool record_sizes(nb::handle rows, RecordSizes& out) {
    if (!nb::isinstance<RecordRows>(rows)) return false;
    out = nb::inst_ptr<RecordRows>(rows)->sizes();
    return true;
}
SDIM_FIRST_CALL void draw_records(nb::handle rows, uint64_t start, uint64_t gamma, int64_t count, const uint8_t* det, uint8_t* out, int item, Isa isa) {
    const RecordRows& from = *nb::inst_ptr<RecordRows>(rows);
    const RecordSizes sizes = from.sizes();
    Job job{start, gamma, 0, count, sizes.detectors ? det : nullptr, sizes.det_stride, out, item, Write::all, isa};
    from.draw(job);
}
SDIM_FIRST_CALL bool draw_records(nb::handle rows, uint64_t start, uint64_t gamma, int64_t count, const SmallFrame& noise, bool from_table, uint8_t* out,
                  int item, Isa isa) {
    const Job job{start, gamma, 0, count, nullptr, 0, out, item, Write::all, isa};
    return nb::inst_ptr<RecordRows>(rows)->draw_columns(job, noise, from_table);
}
Relations relations_of(nb::handle rows) { return nb::inst_ptr<RecordRows>(rows)->relations(); }
nb::object own_rows(RowsPointer rows) { return nb::cast(rows.release(), nb::rv_policy::take_ownership); }

namespace {

template <class T>
nb::object as_array(std::vector<T>&& values) {
    auto kept = std::make_unique<std::vector<T>>(std::move(values));
    T* data = kept->data();
    const size_t size = kept->size();
    nb::capsule owner(kept.release(), [](void* p) noexcept { delete static_cast<std::vector<T>*>(p); });
    return nb::cast(nb::ndarray<nb::numpy, T, nb::ndim<1>>(data, {size}, owner));
}

// For rows with the M and M_X records alone, from the gates as rows (code, a, b) and the relations: the masks of the terms and
// of the relations that stay, the slot of each record for RecordRows, and the number of columns. A record reads earlier ones
// only, so one way back through the relations finds the RESET records that something reads. A record that its relation fixes
// in part has a fill, so without the relation it is a random one.
nb::tuple measured_relations(I64 gates, I64 ends, I64 rows, I64 factors) {
    std::vector<uint8_t> resets;
    for (size_t g = 0; g + 2 < gates.shape(0); g += 3) {
        const int64_t code = gates.data()[g];
        if (code >= 14 && code <= 16) resets.push_back(code == 16);
    }
    const size_t n = resets.size(), terms = rows.shape(0);
    const auto invalid = [] { return nb::value_error("measured_relations: the relations are not valid"); };
    if (ends.shape(0) == 0 || ends.data()[0] != 0 || ends.data()[ends.shape(0) - 1] != static_cast<int64_t>(terms) || factors.shape(0) != terms) throw invalid();
    for (size_t t = 0; t < terms; ++t) {
        if (rows.data()[t] < 0 || rows.data()[t] >= static_cast<int64_t>(n)) throw invalid();
    }
    const size_t relations = ends.shape(0) - 1;
    for (size_t i = 0; i < relations; ++i) {
        if (ends.data()[i] >= ends.data()[i + 1]) throw invalid();
    }
    std::vector<uint8_t> fixed(n, 0), read(n, 0);
    auto kept_terms = std::make_unique<bool[]>(terms), stays = std::make_unique<bool[]>(relations);
    for (size_t i = relations; i-- > 0;) {
        const int64_t from = ends.data()[i], last = ends.data()[i + 1] - 1;
        const auto lead = static_cast<size_t>(rows.data()[last]);
        fixed[lead] = factors.data()[last] == 1;
        stays[i] = read[lead] || !resets[lead];
        std::fill(kept_terms.get() + from, kept_terms.get() + last + 1, stays[i]);
        for (int64_t t = from; stays[i] && t < last; ++t) read[static_cast<size_t>(rows.data()[t])] = 1;
    }
    std::vector<int64_t> slots(n);
    int64_t columns = 0;
    for (size_t r = 0; r < n; ++r) {
        if (!resets[r]) slots[r] = columns++;
    }
    int64_t slot = columns;
    for (size_t r = 0; r < n; ++r) {
        if (resets[r]) slots[r] = read[r] ? slot++ : fixed[r] ? -2 : -1;
    }
    const auto mask = [](std::unique_ptr<bool[]> values, size_t size) {
        bool* data = values.release();
        nb::capsule owner(data, [](void* p) noexcept { delete[] static_cast<bool*>(p); });
        return nb::cast(nb::ndarray<nb::numpy, bool, nb::ndim<1>>(data, {size}, owner));
    };
    return nb::make_tuple(mask(std::move(kept_terms), terms), mask(std::move(stays), relations), as_array(std::move(slots)), columns);
}

// Adds a row of numbers below q to each of the rows, mod q. `back` has q minus the number, mod 2**(8 sizeof(T)), so nothing
// has to be wider than T.
template <class T>
SDIM_RR_INLINE void add_row(T* rows, int64_t count, int64_t width, const T* back, T q) {
    for (int64_t s = 0; s < count; ++s, rows += width) {
        for (int64_t c = 0; c < width; ++c) {
            const T x = rows[c], b = back[c];
            rows[c] = static_cast<T>(x - b + (x < b ? q : T{0}));
        }
    }
}
template <class T>
void add_row_plain(T* rows, int64_t count, int64_t width, const T* back, T q) { add_row(rows, count, width, back, q); }
#ifdef SDIM_RR_X86
template <class T>
SDIM_RR_TARGET("avx2") void add_row_avx2(T* rows, int64_t count, int64_t width, const T* back, T q) { add_row(rows, count, width, back, q); }
#endif

template <class T>
void add_reference_as(void* rows, int64_t count, int64_t width, const int64_t* reference, int64_t q, Isa isa) {
    std::vector<T> back(static_cast<size_t>(width));
    for (int64_t c = 0; c < width; ++c) {
        if (reference[c] < 0 || reference[c] >= q) throw nb::value_error("add_reference: a value is not below q");
        back[static_cast<size_t>(c)] = reference[c] ? static_cast<T>(q - reference[c]) : T{0};
    }
#ifdef SDIM_RR_X86
    if (isa != Isa::scalar) return add_row_avx2(static_cast<T*>(rows), count, width, back.data(), static_cast<T>(q));
#endif
    (void)isa;
    add_row_plain(static_cast<T*>(rows), count, width, back.data(), static_cast<T>(q));
}

// Adds the outcomes of the reference shot to rows of shifts, both below q, in an array of any integer type that holds q - 1.
void add_reference(nb::handle array, nb::ndarray<const int64_t, nb::ndim<1>, nb::c_contig, nb::device::cpu> reference, int64_t q,
                   const std::string& isa_text) {
    Isa isa;
    if (!isa_from_name(isa_text, isa) || !isa_supported(isa) || q < 1 || q > int64_t{1} << 32) throw nb::value_error("add_reference: an argument is not valid");
    Py_buffer view;
    if (PyObject_GetBuffer(array.ptr(), &view, PyBUF_WRITABLE | PyBUF_C_CONTIGUOUS) != 0) throw nb::python_error();
    struct Release {
        Py_buffer* view;
        ~Release() { PyBuffer_Release(view); }
    } release{&view};
    const auto item = static_cast<int>(view.itemsize);
    if (view.ndim != 2 || view.shape[1] != static_cast<Py_ssize_t>(reference.shape(0)) || (item != 1 && item != 2 && item != 4 && item != 8) ||
        (item < 4 && q > int64_t{1} << 8 * item)) {
        throw nb::value_error("add_reference: an array has the wrong shape or type");
    }
    const int64_t count = view.shape[0], width = view.shape[1];
    const int64_t* from = reference.data();
    nb::gil_scoped_release unlocked;
    if (item == 1) add_reference_as<uint8_t>(view.buf, count, width, from, q, isa);
    else if (item == 2) add_reference_as<uint16_t>(view.buf, count, width, from, q, isa);
    else if (item == 4) add_reference_as<uint32_t>(view.buf, count, width, from, q, isa);
    else add_reference_as<uint64_t>(view.buf, count, width, from, q, isa);
}

}  // namespace

void bind_record_rows(nb::module_& m) {
    m.def("measured_relations", &measured_relations, "gates"_a, "ends"_a, "rows"_a, "factors"_a);
    m.def("add_reference", &add_reference, "rows"_a, "reference"_a.noconvert(), "q"_a, "isa"_a);
    nb::class_<RecordRows>(m, "RecordRows")
        .def(nb::init<int64_t, int64_t, int64_t, I64, I64, I64, I64, nb::object, int64_t>(), "q"_a, "records"_a, "fill_width"_a,
             "ends"_a, "rows"_a, "factors"_a, "constants"_a, "slots"_a = nb::none(), "columns"_a = 0)
        .def("sample", &RecordRows::sample, "start"_a, "gamma"_a, "first"_a, "count"_a, "det"_a.none(), "out"_a, "packed"_a,
             "isa"_a, "stream"_a, "noise"_a = nb::none(), "from_table"_a = false)
        .def("fills", &RecordRows::fills)
        .def("_choose_shifts", &RecordRows::choose_shifts)
        .def("_shifted", &RecordRows::shifted)
        .def("detectors", &RecordRows::detectors)
        .def("value_bytes", &RecordRows::bytes);
}

}  // namespace sdim_native
