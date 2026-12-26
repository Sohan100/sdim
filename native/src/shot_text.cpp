// The shot formats that are read or written one value at a time: 01 at q > 2, hits, dets and r8
// (see sdim/_shots.py, whose Python route gives the same bytes and the same errors).  The fixed
// layouts (01 at q = 2 as written, b8, ptb64) are NumPy there.  Integer work only.
#include "compile.hpp"

#include <nanobind/ndarray.h>
#include <nanobind/stl/tuple.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <string>
#include <tuple>
#include <vector>

namespace nb = nanobind;
using namespace nb::literals;

namespace sdim_native {
namespace {

enum Format : int { k01 = 0, kHits = 1, kDets = 2, kR8 = 3 };

// The error codes of shots_decode; sdim/_shots.py words them.
enum Error : int {
    kNone = 0,
    kCut,           // the file ends inside a shot
    kCharacter,     // a character that cannot be here
    kShort,         // 01: the line ends early
    kLong,          // 01: the line has more values than columns
    kIndex,         // an index past the last column
    kValue,         // a value that is not a residue
    kTwice,         // q > 2: a column named twice
    kPast,          // r8: a run past the end of the shot
};

struct Spec {
    int format;
    size_t columns;
    uint64_t q;
    size_t counts[3];  // dets: M, D, L columns
    int width;         // r8 at q > 2: bytes of a value
};

struct Writer {
    std::string out;
    void number(uint64_t v) {
        char digits[24];
        int n = 0;
        do {
            digits[n++] = static_cast<char>('0' + v % 10);
            v /= 10;
        } while (v);
        while (n) out.push_back(digits[--n]);
    }
    void run(size_t zeros) {
        for (; zeros >= 255; zeros -= 255) out.push_back(static_cast<char>(255));
        out.push_back(static_cast<char>(zeros));
    }
};

template <class T>
void encode(const Spec& spec, const T* values, size_t shots, Writer& w) {
    const size_t n = spec.columns;
    const bool qudits = spec.q > 2;
    for (size_t s = 0; s < shots; ++s) {
        const T* row = values + s * n;
        switch (spec.format) {
            case k01:
                for (size_t c = 0; c < n; ++c) {
                    if (qudits && c) w.out.push_back(',');
                    w.number(row[c]);
                }
                w.out.push_back('\n');
                break;
            case kHits: {
                bool first = true;
                for (size_t c = 0; c < n; ++c) {
                    if (!row[c]) continue;
                    if (!first) w.out.push_back(',');
                    first = false;
                    w.number(c);
                    if (qudits) {
                        w.out.push_back('=');
                        w.number(row[c]);
                    }
                }
                w.out.push_back('\n');
                break;
            }
            case kDets: {
                w.out += "shot";
                size_t c = 0;
                for (int kind = 0; kind < 3; ++kind) {
                    for (size_t i = 0; i < spec.counts[kind]; ++i, ++c) {
                        if (!row[c]) continue;
                        w.out.push_back(' ');
                        w.out.push_back("MDL"[kind]);
                        w.number(i);
                        if (qudits) {
                            w.out.push_back('=');
                            w.number(row[c]);
                        }
                    }
                }
                w.out.push_back('\n');
                break;
            }
            default: {  // r8
                size_t next = 0;
                for (size_t c = 0; c < n; ++c) {
                    if (!row[c]) continue;
                    w.run(c - next);
                    next = c + 1;
                    if (qudits) {
                        const uint64_t v = row[c];
                        for (int b = 0; b < spec.width; ++b) w.out.push_back(static_cast<char>(v >> (8 * b)));
                    }
                }
                w.run(n - next);
            }
        }
    }
}

struct Cursor {
    const uint8_t* data;
    size_t size, at;
    bool final;  // no bytes follow `size`
    bool more() const { return at < size; }
    uint8_t peek() const { return data[at]; }
    bool peek_is(char c) const { return more() && data[at] == static_cast<uint8_t>(c); }
};

enum Step : int { kShot, kEnd, kNeed, kFail };

struct Failure {
    int code = kNone;
    size_t at = 0;
    uint64_t detail = 0;
    Step set(int c, size_t position, uint64_t d = 0) {
        code = c;
        at = position;
        detail = d;
        return kFail;
    }
};

// Running out of bytes is a cut shot at the end of the file, and a wait for more otherwise.
inline Step starved(const Cursor& in, Failure& f) { return in.final ? f.set(kCut, in.at) : kNeed; }

// A decimal number, saturating; the caller checks its range.
inline Step number(Cursor& in, uint64_t& v, Failure& f) {
    if (!in.more()) return starved(in, f);
    if (in.peek() < '0' || in.peek() > '9') return f.set(kCharacter, in.at, in.peek());
    v = 0;
    constexpr uint64_t top = uint64_t{1} << 60;      // as _py_decode: a larger number is this one
    while (in.more() && in.peek() >= '0' && in.peek() <= '9') {
        v = std::min<uint64_t>(v * 10 + (in.peek() - '0'), top);
        ++in.at;
    }
    if (!in.more() && !in.final) return kNeed;
    return kShot;
}

// The end of a line: "\n" or "\r\n".
inline Step newline(Cursor& in, Failure& f) {
    if (!in.more()) return starved(in, f);
    if (in.peek() == '\r') {
        ++in.at;
        if (!in.more()) return starved(in, f);
    }
    if (in.peek() != '\n') return f.set(kCharacter, in.at, in.peek());
    ++in.at;
    return kShot;
}

#define SDIM_STEP(x)                        \
    do {                                    \
        const Step step_ = (x);             \
        if (step_ != kShot) return step_;   \
    } while (0)

// One shot into `row`, which is zeros; `seen` is scratch of q > 2 (the columns named so far).
template <class T>
Step shot(const Spec& spec, Cursor& in, T* row, std::vector<uint8_t>& seen, Failure& f) {
    const size_t n = spec.columns;
    const bool qudits = spec.q > 2;
    const auto put = [&](size_t column, size_t at) -> Step {
        // The value after "column=" of hits and dets.
        uint64_t v = 1;
        if (qudits) {
            if (!in.more()) return starved(in, f);
            if (in.peek() != '=') return f.set(kCharacter, in.at, in.peek());
            ++in.at;
            const size_t start = in.at;
            SDIM_STEP(number(in, v, f));
            if (v >= spec.q) return f.set(kValue, start, v);
            if (seen[column]) return f.set(kTwice, at, column);
            seen[column] = 1;
        }
        // At q = 2, hits adds a repeated index (Stim does) and dets sets it.
        row[column] = static_cast<T>(!qudits && spec.format == kHits ? row[column] ^ 1 : v);
        return kShot;
    };
    switch (spec.format) {
        case k01: {
            if (!in.more()) return in.final ? kEnd : kNeed;
            for (size_t c = 0; c < n; ++c) {
                if (!in.more()) return starved(in, f);
                if (in.peek() == '\n' || in.peek() == '\r') return f.set(kShort, in.at, c);
                if (!qudits) {
                    const uint8_t b = in.peek();
                    if (b != '0' && b != '1') return f.set(kCharacter, in.at, b);
                    row[c] = static_cast<T>(b - '0');
                    ++in.at;
                    continue;
                }
                if (c) {
                    if (in.peek() != ',') return f.set(kCharacter, in.at, in.peek());
                    ++in.at;
                }
                const size_t start = in.at;
                uint64_t v;
                SDIM_STEP(number(in, v, f));
                if (v >= spec.q) return f.set(kValue, start, v);
                row[c] = static_cast<T>(v);
            }
            if (in.more() && in.peek() != '\n' && in.peek() != '\r') return f.set(kLong, in.at, n);
            return newline(in, f);
        }
        case kHits: {
            if (!in.more()) return in.final ? kEnd : kNeed;
            if (qudits) std::fill(seen.begin(), seen.end(), 0);
            if (in.peek() == '\n' || in.peek() == '\r') return newline(in, f);
            for (;;) {
                const size_t start = in.at;
                uint64_t column;
                SDIM_STEP(number(in, column, f));
                if (column >= n) return f.set(kIndex, start, column);
                SDIM_STEP(put(column, start));
                // As Stim reads it: one "\r" may stand before the comma as before the newline.
                if (in.peek_is('\r')) ++in.at;
                if (!in.more()) return starved(in, f);
                if (in.peek() != ',') {
                    if (in.peek() != '\n') return f.set(kCharacter, in.at, in.peek());
                    ++in.at;
                    return kShot;
                }
                ++in.at;
            }
        }
        case kDets: {
            // Blank lines and indentation before "shot" are skipped.
            while (in.more() && (in.peek() == ' ' || in.peek() == '\t' || in.peek() == '\n' || in.peek() == '\r')) ++in.at;
            if (!in.more()) return in.final ? kEnd : kNeed;
            if (qudits) std::fill(seen.begin(), seen.end(), 0);
            for (const char* c = "shot"; *c; ++c) {
                if (!in.more()) return starved(in, f);
                if (in.peek() != static_cast<uint8_t>(*c)) return f.set(kCharacter, in.at, in.peek());
                ++in.at;
            }
            for (;;) {
                // One "\r" may stand before the space, the newline or the end of the file.
                if (in.peek_is('\r')) ++in.at;
                if (!in.more()) return in.final ? kShot : kNeed;
                if (in.peek() == '\n') {
                    ++in.at;
                    return kShot;
                }
                if (in.peek() != ' ') return f.set(kCharacter, in.at, in.peek());
                ++in.at;
                if (!in.more()) return starved(in, f);
                const size_t start = in.at;
                const uint8_t prefix = in.peek();
                const int kind = prefix == 'M' ? 0 : prefix == 'D' ? 1 : prefix == 'L' ? 2 : -1;
                if (kind < 0) return f.set(kCharacter, in.at, prefix);
                ++in.at;
                uint64_t i;
                SDIM_STEP(number(in, i, f));
                if (i >= spec.counts[kind]) return f.set(kIndex, start, i);
                size_t column = i;
                for (int k = 0; k < kind; ++k) column += spec.counts[k];
                SDIM_STEP(put(column, start));
            }
        }
        default: {  // r8
            if (!in.more()) return in.final ? kEnd : kNeed;
            size_t position = 0;
            for (;;) {
                if (!in.more()) return starved(in, f);
                const size_t start = in.at;
                const uint8_t b = in.data[in.at++];
                position += b;
                // At once, so that a file of 0xFF bytes is not read whole.
                if (position > n) return f.set(kPast, start, position);
                if (b == 255) continue;
                if (position == n) return kShot;
                uint64_t v = 1;
                if (qudits) {
                    if (in.size - in.at < static_cast<size_t>(spec.width)) {
                        in.at = in.size;
                        return starved(in, f);
                    }
                    const size_t value_at = in.at;
                    v = 0;
                    for (int k = 0; k < spec.width; ++k) v |= uint64_t{in.data[in.at++]} << (8 * k);
                    if (v >= spec.q || v == 0) return f.set(kValue, value_at, v);
                }
                row[position] = static_cast<T>(v);
                ++position;
            }
        }
    }
}

using Values = nb::ndarray<nb::c_contig, nb::ndim<2>, nb::device::cpu>;
using ConstValues = nb::ndarray<nb::ro, nb::c_contig, nb::ndim<2>, nb::device::cpu>;

Spec make_spec(int format, size_t columns, uint64_t q, const std::tuple<size_t, size_t, size_t>& counts, int width) {
    Spec spec{format, columns, q, {std::get<0>(counts), std::get<1>(counts), std::get<2>(counts)}, width};
    if (format < 0 || format > kR8 || (width != 1 && width != 2 && width != 4)) throw nb::value_error("shots: format");
    if (format == kDets && spec.counts[0] + spec.counts[1] + spec.counts[2] != columns) {
        throw nb::value_error("shots: counts");
    }
    return spec;
}

nb::bytes shots_encode(int format, uint64_t q, std::tuple<size_t, size_t, size_t> counts, int width,
                       ConstValues values) {
    const Spec spec = make_spec(format, values.shape(1), q, counts, width);
    const size_t shots = values.shape(0);
    Writer w;
    const int itemsize = static_cast<int>(values.itemsize());
    if (itemsize != 1 && itemsize != 2 && itemsize != 4) throw nb::value_error("shots: dtype");
    {
        nb::gil_scoped_release release;
        if (itemsize == 1) encode(spec, static_cast<const uint8_t*>(values.data()), shots, w);
        else if (itemsize == 2) encode(spec, static_cast<const uint16_t*>(values.data()), shots, w);
        else encode(spec, static_cast<const uint32_t*>(values.data()), shots, w);
    }
    return nb::bytes(w.out.data(), w.out.size());
}

// The 01 lines of rows of bits, one byte for each.
nb::bytes shots_lines(nb::ndarray<const uint8_t, nb::ro, nb::c_contig, nb::ndim<2>, nb::device::cpu> values) {
    const size_t shots = values.shape(0), n = values.shape(1);
    if (shots > static_cast<size_t>(PY_SSIZE_T_MAX) / (n + 1)) throw nb::value_error("shots: size");
    nb::bytes made = nb::steal<nb::bytes>(PyBytes_FromStringAndSize(nullptr, static_cast<Py_ssize_t>(shots * (n + 1))));
    if (!made.is_valid()) throw nb::python_error();
    // Nothing else has seen the object yet, so its bytes can still be written.
    auto* to = reinterpret_cast<uint8_t*>(PyBytes_AS_STRING(made.ptr()));
    const uint8_t* from = values.data();
    nb::gil_scoped_release release;
    for (size_t i = 0; i < shots; ++i, from += n, to += n + 1) {
        for (size_t k = 0; k < n; ++k) to[k] = static_cast<uint8_t>(from[k] + '0');
        to[n] = '\n';
    }
    return made;
}

// (shots read into out, bytes consumed, error code, error position, detail).  Stops at the last
// whole shot of `data`, at the last row of `out`, or at an error.
template <class T>
std::tuple<size_t, size_t, int, size_t, uint64_t> decode(const Spec& spec, Cursor in, T* out, size_t rows) {
    std::vector<uint8_t> seen(spec.q > 2 ? spec.columns : 0);
    Failure f;
    size_t done = 0, consumed = in.at;
    while (done < rows) {
        T* row = out + done * spec.columns;
        std::fill(row, row + spec.columns, T{0});
        const Step step = shot(spec, in, row, seen, f);
        if (step == kShot) {
            ++done;
            consumed = in.at;
            continue;
        }
        if (step == kEnd) consumed = in.at;
        // A cut r8 shot is named by the byte it starts at, as a cut b8 record is.
        if (step == kFail && f.code == kCut && spec.format == kR8) f.at = consumed;
        break;
    }
    return {done, consumed, f.code, f.at, f.detail};
}

std::tuple<size_t, size_t, int, size_t, uint64_t> shots_decode(int format, uint64_t q,
                                                               std::tuple<size_t, size_t, size_t> counts, int width,
                                                               nb::bytes data, size_t start, bool final,
                                                               Values out) {
    const Spec spec = make_spec(format, out.shape(1), q, counts, width);
    if (start > data.size()) throw nb::value_error("shots: start");
    const Cursor in{reinterpret_cast<const uint8_t*>(data.c_str()), data.size(), start, final};
    const int itemsize = static_cast<int>(out.itemsize());
    if (itemsize != 1 && itemsize != 2 && itemsize != 4) throw nb::value_error("shots: dtype");
    nb::gil_scoped_release release;
    if (itemsize == 1) return decode(spec, in, static_cast<uint8_t*>(out.data()), out.shape(0));
    if (itemsize == 2) return decode(spec, in, static_cast<uint16_t*>(out.data()), out.shape(0));
    return decode(spec, in, static_cast<uint32_t*>(out.data()), out.shape(0));
}

// ptb64: per group of 64 shots, per column, one little-endian uint64 per bit plane, shot s in bit s.
// So byte b of a word holds shots 8b..8b+7, and both directions work on 8 shots at a time.

// The 8x8 bit matrix of 8 bytes, transposed: bit j of byte i goes to bit i of byte j.
inline uint64_t transpose8(uint64_t x) {
    uint64_t t = (x ^ (x >> 7)) & 0x00AA00AA00AA00AAull;
    x ^= t ^ (t << 7);
    t = (x ^ (x >> 14)) & 0x0000CCCC0000CCCCull;
    x ^= t ^ (t << 14);
    t = (x ^ (x >> 28)) & 0x00000000F0F0F0F0ull;
    return x ^ t ^ (t << 28);
}

constexpr uint64_t kLows = 0x0101010101010101ull;

// `out`: 8 * columns * planes bytes per group.  `values`: (64 * groups, columns).
template <class T>
void planes_pack(const T* values, size_t groups, size_t n, int planes, uint8_t* out) {
    for (size_t g = 0; g < groups; ++g, out += 8 * n * planes) {
        for (size_t b = 0; b < 8; ++b) {
            const T* rows = values + (64 * g + 8 * b) * n;
            size_t c = 0;
            if constexpr (sizeof(T) == 1) {
                // Eight columns at once: byte j of row[i] is shot i of column c + j.
                for (; c + 8 <= n; c += 8) {
                    uint64_t row[8];
                    for (int i = 0; i < 8; ++i) std::memcpy(&row[i], rows + i * n + c, 8);
                    for (int p = 0; p < planes; ++p) {
                        uint64_t bits = 0;
                        for (int i = 0; i < 8; ++i) bits |= ((row[i] >> p) & kLows) << i;
                        for (int j = 0; j < 8; ++j) out[((c + j) * planes + p) * 8 + b] = static_cast<uint8_t>(bits >> (8 * j));
                    }
                }
            }
            for (; c < n; ++c) {
                for (int low = 0; low < planes; low += 8) {
                    uint64_t x = 0;
                    for (int i = 0; i < 8; ++i) x |= uint64_t{(static_cast<uint32_t>(rows[i * n + c]) >> low) & 255u} << (8 * i);
                    x = transpose8(x);
                    for (int p = low; p < planes && p < low + 8; ++p) out[(c * planes + p) * 8 + b] = static_cast<uint8_t>(x >> (8 * (p - low)));
                }
            }
        }
    }
}

template <class T>
void planes_unpack(const uint8_t* data, size_t groups, size_t n, int planes, T* values) {
    for (size_t g = 0; g < groups; ++g, data += 8 * n * planes) {
        for (size_t b = 0; b < 8; ++b) {
            T* rows = values + (64 * g + 8 * b) * n;
            size_t c = 0;
            if constexpr (sizeof(T) == 1) {
                for (; c + 8 <= n; c += 8) {
                    uint64_t row[8] = {};
                    for (int p = 0; p < planes; ++p) {
                        uint64_t bits = 0;
                        for (int j = 0; j < 8; ++j) bits |= uint64_t{data[((c + j) * planes + p) * 8 + b]} << (8 * j);
                        for (int i = 0; i < 8; ++i) row[i] |= ((bits >> i) & kLows) << p;
                    }
                    for (int i = 0; i < 8; ++i) std::memcpy(rows + i * n + c, &row[i], 8);
                }
            }
            for (; c < n; ++c) {
                uint32_t value[8] = {};
                for (int low = 0; low < planes; low += 8) {
                    uint64_t x = 0;
                    for (int p = low; p < planes && p < low + 8; ++p) x |= uint64_t{data[(c * planes + p) * 8 + b]} << (8 * (p - low));
                    x = transpose8(x);
                    for (int i = 0; i < 8; ++i) value[i] |= static_cast<uint32_t>((x >> (8 * i)) & 255u) << low;
                }
                for (int i = 0; i < 8; ++i) rows[i * n + c] = static_cast<T>(value[i]);
            }
        }
    }
}

nb::bytes shots_pack_planes(int planes, ConstValues values) {
    const size_t shots = values.shape(0), n = values.shape(1);
    const int itemsize = static_cast<int>(values.itemsize());
    if (planes < 1 || planes > 8 * itemsize || shots % 64) throw nb::value_error("shots: planes");
    std::string out(shots / 8 * n * planes, '\0');
    uint8_t* to = reinterpret_cast<uint8_t*>(out.data());
    {
        nb::gil_scoped_release release;
        if (itemsize == 1) planes_pack(static_cast<const uint8_t*>(values.data()), shots / 64, n, planes, to);
        else if (itemsize == 2) planes_pack(static_cast<const uint16_t*>(values.data()), shots / 64, n, planes, to);
        else if (itemsize == 4) planes_pack(static_cast<const uint32_t*>(values.data()), shots / 64, n, planes, to);
        else throw nb::value_error("shots: dtype");
    }
    return nb::bytes(out.data(), out.size());
}

void shots_unpack_planes(int planes, nb::bytes data, size_t start, Values out) {
    const size_t shots = out.shape(0), n = out.shape(1);
    const int itemsize = static_cast<int>(out.itemsize());
    if (planes < 1 || planes > 8 * itemsize || shots % 64 || start > data.size() ||
        data.size() - start < shots / 8 * n * planes) {
        throw nb::value_error("shots: planes");
    }
    const uint8_t* from = reinterpret_cast<const uint8_t*>(data.c_str()) + start;
    nb::gil_scoped_release release;
    if (itemsize == 1) planes_unpack(from, shots / 64, n, planes, static_cast<uint8_t*>(out.data()));
    else if (itemsize == 2) planes_unpack(from, shots / 64, n, planes, static_cast<uint16_t*>(out.data()));
    else if (itemsize == 4) planes_unpack(from, shots / 64, n, planes, static_cast<uint32_t*>(out.data()));
    else throw nb::value_error("shots: dtype");
}

}  // namespace

void bind_shot_text(nb::module_& m) {
    m.def("shots_lines", &shots_lines, "values"_a.noconvert());
    m.def("shots_encode", &shots_encode, "format"_a, "q"_a, "counts"_a, "width"_a, "values"_a.noconvert());
    m.def("shots_pack_planes", &shots_pack_planes, "planes"_a, "values"_a.noconvert());
    m.def("shots_unpack_planes", &shots_unpack_planes, "planes"_a, "data"_a, "start"_a, "out"_a.noconvert());
    m.def("shots_decode", &shots_decode, "format"_a, "q"_a, "counts"_a, "width"_a, "data"_a, "start"_a,
          "final"_a, "out"_a.noconvert());
}

}  // namespace sdim_native
