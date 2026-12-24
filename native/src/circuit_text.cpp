// Text with loops: what is the same in each round is made once and copied.
#include "circuit_text.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>

namespace nb = nanobind;

namespace sdim_native {

void append_number(std::string& out, long long value) {
    char buffer[24];
    char* end = buffer + sizeof(buffer);
    char* p = end;
    unsigned long long v = value < 0 ? 0ULL - static_cast<unsigned long long>(value)
                                     : static_cast<unsigned long long>(value);
    do {
        *--p = static_cast<char>('0' + v % 10);
        v /= 10;
    } while (v);
    if (value < 0) *--p = '-';
    out.append(p, static_cast<std::size_t>(end - p));
}

bool append_float(std::string& out, double value) {
    char* text = PyOS_double_to_string(value, 'r', 0, Py_DTSF_ADD_DOT_0, nullptr);
    if (!text) {
        PyErr_Clear();
        return false;
    }
    out += text;
    PyMem_Free(text);
    return true;
}

// ------------------------------------------------------------------ building

void LoopText::close_text() {
    if (pool.size() == text_from_ && records == text_records_ && detectors == text_detectors_) return;
    Piece piece{kText};
    piece.at = static_cast<std::int64_t>(text_from_);
    piece.size = static_cast<std::int64_t>(pool.size() - text_from_);
    piece.records = records - text_records_;
    piece.detectors = detectors - text_detectors_;
    pieces.push_back(piece);
    text_from_ = pool.size();
    text_records_ = records;
    text_detectors_ = detectors;
}

void LoopText::add_record(std::int64_t number) {
    close_text();
    Piece piece{kRecord};
    piece.at = number;
    pieces.push_back(piece);
    for (const Open& loop : open_) pieces[loop.piece].uniform = false;
}

void LoopText::add_coordinates() {
    close_text();
    pieces.push_back(Piece{kCoordinates});
    for (const Open& loop : open_) pieces[loop.piece].uniform = false;
}

void LoopText::open_loop(std::int64_t times) {
    close_text();
    open_.push_back({pieces.size(), records, detectors});
    Piece piece{kLoop};
    piece.at = times;
    pieces.push_back(piece);
}

void LoopText::close_loop() {
    close_text();
    const Open open = open_.back();
    open_.pop_back();
    Piece& loop = pieces[open.piece];
    loop.size = static_cast<std::int64_t>(pieces.size() - open.piece - 1);
    loop.records = records - open.records;
    loop.detectors = detectors - open.detectors;
    records = open.records + loop.at * loop.records;
    detectors = open.detectors + loop.at * loop.detectors;
    if (loop.at == 0 || loop.size == 0) {
        pieces.resize(open.piece);
        // What the rounds that never ran have written.
        std::size_t used = 0;
        for (const Piece& piece : pieces)
            if (piece.kind == kText) used = static_cast<std::size_t>(piece.at + piece.size);
        pool.resize(used);
        text_from_ = used;
    }
    text_records_ = records;
    text_detectors_ = detectors;
}

void LoopText::finish() { close_text(); }

void LoopText::replace(const std::vector<Change>& changes) {
    if (changes.empty()) return;
    std::string made;
    made.reserve(pool.size());
    std::size_t next = 0;
    // The texts of the pieces follow each other in the pool.
    for (Piece& piece : pieces) {
        if (piece.kind != kText) continue;
        const std::int64_t start = static_cast<std::int64_t>(made.size()), end = piece.at + piece.size;
        std::int64_t at = piece.at;
        for (; next < changes.size() && changes[next].from < end; ++next) {
            made.append(pool, static_cast<std::size_t>(at), static_cast<std::size_t>(changes[next].from - at));
            made += changes[next].text;
            at = changes[next].to;
        }
        made.append(pool, static_cast<std::size_t>(at), static_cast<std::size_t>(end - at));
        piece.at = start;
        piece.size = static_cast<std::int64_t>(made.size()) - start;
    }
    pool = std::move(made);
}

// ------------------------------------------------------------------ writing

namespace {

constexpr std::size_t kBlock = std::size_t{1} << 20;

void check_signals() {
    if (PyErr_CheckSignals() < 0) throw nb::python_error();
}

class StringSink final : public TextSink {
public:
    std::string out;
    void append(const char* data, std::size_t size) override { out.append(data, size); }
    void repeat(const char* data, std::size_t size, std::int64_t times) override {
        const std::size_t whole = size * static_cast<std::size_t>(times);
        if (out.capacity() - out.size() < whole) out.reserve(std::max(out.size() + whole, 2 * out.capacity()));
        for (std::int64_t i = 0; i < times; ++i) out.append(data, size);
    }
};

// Copies `times` rounds of data to `to`. A short round is doubled first, so that the copies are long.
void fill(char* to, const char* data, std::size_t size, std::int64_t times) {
    const std::size_t whole = size * static_cast<std::size_t>(times);
    std::size_t done = std::min(whole, size);
    std::memcpy(to, data, done);
    std::size_t since = 0;
    while (done < whole) {
        const std::size_t source = std::min(done, std::max(size, kBlock / 4 / size * size));
        const std::size_t n = std::min(source, whole - done);
        std::memcpy(to + done, to, n);
        done += n;
        since += n;
        if (since >= 64 * kBlock) {
            check_signals();
            since = 0;
        }
    }
}

// An ASCII str, made in place, so that the text is in memory once.
class AsciiSink final : public TextSink {
public:
    explicit AsciiSink(std::int64_t size) : room_(static_cast<std::size_t>(size)) {
        made_ = PyUnicode_New(static_cast<Py_ssize_t>(room_), 127);
        if (made_ == nullptr) throw nb::python_error();
    }
    ~AsciiSink() override { Py_XDECREF(made_); }
    void append(const char* data, std::size_t size) override {
        grow(size);
        std::memcpy(data_at(), data, size);
        used_ += size;
        if ((counted_ += size) >= 64 * kBlock) {
            counted_ = 0;
            check_signals();
        }
    }
    void repeat(const char* data, std::size_t size, std::int64_t times) override {
        if (size == 0 || times == 0) return;
        grow(size * static_cast<std::size_t>(times));
        fill(data_at(), data, size, times);
        used_ += size * static_cast<std::size_t>(times);
    }
    nb::object take() {
        if (used_ != room_ && PyUnicode_Resize(&made_, static_cast<Py_ssize_t>(used_)) < 0) throw nb::python_error();
        PyObject* made = made_;
        made_ = nullptr;
        return nb::steal(made);
    }

private:
    char* data_at() { return static_cast<char*>(PyUnicode_DATA(made_)) + used_; }
    void grow(std::size_t more) {
        if (more <= room_ - used_) return;
        const std::size_t size = std::max(used_ + more, room_ + room_ / 4 + 1024);
        if (size > static_cast<std::size_t>(std::numeric_limits<Py_ssize_t>::max()) / 2) throw std::bad_alloc();
        if (PyUnicode_Resize(&made_, static_cast<Py_ssize_t>(size)) < 0) throw nb::python_error();
        room_ = size;
    }
    PyObject* made_ = nullptr;
    std::size_t room_, used_ = 0, counted_ = 0;
};

// Calls write(memoryview) with pieces of about kBlock bytes, or with whole rounds that are longer.
class CallSink final : public TextSink {
public:
    explicit CallSink(nb::handle write) : write_(write) {}
    void append(const char* data, std::size_t size) override {
        held_.append(data, size);
        if (held_.size() >= kBlock) flush();
    }
    void repeat(const char* data, std::size_t size, std::int64_t times) override {
        if (size == 0) return;
        if (size * static_cast<std::size_t>(times) < kBlock) {
            for (std::int64_t i = 0; i < times; ++i) held_.append(data, size);
            if (held_.size() >= kBlock) flush();
            return;
        }
        flush();
        std::string several;
        const auto many = std::min(times, static_cast<std::int64_t>(kBlock / size));
        if (many > 1) {
            several.resize(size * static_cast<std::size_t>(many));
            fill(several.data(), data, size, many);
            for (; times >= many; times -= many) give(several.data(), several.size());
        }
        for (; times > 0; --times) append(data, size);
    }
    void flush() {
        if (!held_.empty()) give(held_.data(), held_.size());
        held_.clear();
    }

private:
    void give(const char* data, std::size_t size) {
        nb::object view = nb::steal(PyMemoryView_FromMemory(const_cast<char*>(data), static_cast<Py_ssize_t>(size),
                                                            PyBUF_READ));
        if (!view.is_valid()) throw nb::python_error();
        nb::object done = nb::steal(PyObject_CallOneArg(write_.ptr(), view.ptr()));
        // The memory goes away: nobody can read it through the view after this.
        PyObject *type, *value, *trace;
        PyErr_Fetch(&type, &value, &trace);
        nb::object released = nb::steal(PyObject_CallMethod(view.ptr(), "release", nullptr));
        if (type != nullptr) PyErr_Restore(type, value, trace);
        if (!done.is_valid() || !released.is_valid()) throw nb::python_error();
    }
    nb::handle write_;
    std::string held_;
};

}  // namespace

// "(1, 2.5)", or nothing for a detector without coordinates. sdim.stim_io._coords_text writes the same.
void append_place(std::string& out, PyObject* list, std::int64_t detector) {
    if (detector >= PyList_GET_SIZE(list)) return;
    PyObject* place = PyList_GET_ITEM(list, detector);
    const bool tuple = PyTuple_CheckExact(place);
    if (!tuple && !PyList_CheckExact(place)) throw nb::type_error("coordinates are tuples or lists");
    const Py_ssize_t n = tuple ? PyTuple_GET_SIZE(place) : PyList_GET_SIZE(place);
    if (!n) return;
    out += '(';
    for (Py_ssize_t i = 0; i < n; ++i) {
        if (i) out += ", ";
        PyObject* x = tuple ? PyTuple_GET_ITEM(place, i) : PyList_GET_ITEM(place, i);
        double value;
        if (PyFloat_CheckExact(x)) {
            value = PyFloat_AS_DOUBLE(x);
        } else {
            int overflow = 1;
            const long long whole = PyLong_CheckExact(x) ? PyLong_AsLongLongAndOverflow(x, &overflow) : 0;
            if (overflow || whole > (1LL << 52) || whole < -(1LL << 52)) throw nb::type_error("another coordinate");
            value = static_cast<double>(whole);
        }
        if (std::isfinite(value) && std::floor(value) == value) {
            if (std::fabs(value) >= 9.2e18) throw nb::type_error("another coordinate");
            append_number(out, static_cast<long long>(value));
        } else if (!append_float(out, value)) {
            throw nb::type_error("another coordinate");
        }
    }
    out += ')';
}

std::int64_t LoopText::bytes(std::size_t from, std::size_t to) const {
    constexpr std::int64_t most = std::numeric_limits<std::int64_t>::max() / 4;
    std::int64_t sum = 0;
    for (std::size_t i = from; i < to; ++i) {
        const Piece& piece = pieces[i];
        std::int64_t own = 0;
        if (piece.kind == kText) {
            own = piece.size;
        } else if (piece.kind == kLoop) {
            const std::size_t end = i + 1 + static_cast<std::size_t>(piece.size);
            own = bytes(i + 1, end);
            if (own < 0 || (own && piece.at > most / own)) return -1;
            own *= piece.at;
            i = end - 1;
        }
        if (own > most - sum) return -1;
        sum += own;
    }
    return sum;
}

void LoopText::write_pieces(TextSink& sink, std::size_t from, std::size_t to, std::int64_t& seen,
                            std::int64_t& detector, bool blocks) const {
    std::string made;
    for (std::size_t i = from; i < to; ++i) {
        const Piece& piece = pieces[i];
        switch (piece.kind) {
        case kText:
            if (piece.size) sink.append(pool.data() + piece.at, static_cast<std::size_t>(piece.size));
            seen += piece.records;
            detector += piece.detectors;
            break;
        case kRecord:
            made.clear();
            append_number(made, piece.at - seen);
            sink.append(made.data(), made.size());
            break;
        case kCoordinates:
            made.clear();
            append_place(made, coordinates.ptr(), detector);
            sink.append(made.data(), made.size());
            break;
        case kLoop: {
            const std::size_t body = i + 1, end = body + static_cast<std::size_t>(piece.size);
            if (piece.uniform && blocks) {
                write_block(sink, i, 0);
            } else if (piece.uniform && piece.size == 1 && pieces[body].kind == kText) {
                sink.repeat(pool.data() + pieces[body].at, static_cast<std::size_t>(pieces[body].size), piece.at);
            } else if (const std::int64_t size = piece.uniform ? bytes(body, end) : -1;
                       size >= 0 && size <= 8 * static_cast<std::int64_t>(kBlock)) {
                StringSink round;
                std::int64_t none = 0;
                write_pieces(round, body, end, none, none, false);
                sink.repeat(round.out.data(), round.out.size(), piece.at);
            } else {
                for (std::int64_t k = 0; k < piece.at; ++k) {
                    if (k % 4096 == 4095) check_signals();
                    write_pieces(sink, body, end, seen, detector, blocks);
                }
                i = end - 1;
                break;
            }
            seen += piece.at * piece.records;
            detector += piece.at * piece.detectors;
            i = end - 1;
            break;
        }
        }
    }
}

void LoopText::write_block(TextSink& sink, std::size_t loop, int depth) const {
    const std::string indent(static_cast<std::size_t>(4 * depth), ' ');
    std::string made = indent + "REPEAT ";
    append_number(made, pieces[loop].at);
    made += " {\n";
    const std::size_t end = loop + 1 + static_cast<std::size_t>(pieces[loop].size);
    bool any = false;
    for (std::size_t i = loop + 1; i < end; ++i) {
        const Piece& piece = pieces[i];
        if (piece.kind == kLoop) {
            StringSink inside;
            write_block(inside, i, depth + 1);
            any = any || !inside.out.empty();
            made += inside.out;
            i += static_cast<std::size_t>(piece.size);
            continue;
        }
        const std::string_view text(pool.data() + piece.at, static_cast<std::size_t>(piece.size));
        for (std::size_t at = 0; at < text.size();) {
            const std::size_t next = text.find('\n', at);
            made += indent;
            made += "    ";
            made += text.substr(at, next - at + 1);
            at = next + 1;
            any = true;
        }
    }
    if (!any) return;           // a block has at least one line
    made += indent;
    made += "}\n";
    sink.append(made.data(), made.size());
}

void LoopText::write(TextSink& sink) const {
    std::int64_t seen = 0, detector = 0;
    write_pieces(sink, 0, pieces.size(), seen, detector, false);
}

void LoopText::write_blocks(TextSink& sink) const {
    std::int64_t seen = 0, detector = 0;
    write_pieces(sink, 0, pieces.size(), seen, detector, true);
}

nb::object text_str(const LoopText& text, bool blocks) {
    const bool ascii = std::all_of(text.pool.begin(), text.pool.end(), [](char c) { return static_cast<signed char>(c) >= 0; });
    const std::int64_t size = blocks ? static_cast<std::int64_t>(text.pool.size()) : text.bytes(0, text.pieces.size());
    if (size < 0) throw std::bad_alloc();
    if (ascii) {
        AsciiSink sink(size);
        if (blocks) text.write_blocks(sink);
        else text.write(sink);
        return sink.take();
    }
    StringSink sink;
    if (blocks) text.write_blocks(sink);
    else text.write(sink);
    PyObject* made = PyUnicode_DecodeUTF8(sink.out.data(), static_cast<Py_ssize_t>(sink.out.size()), nullptr);
    if (made == nullptr) throw nb::python_error();
    return nb::steal(made);
}

void text_to(const LoopText& text, nb::handle write) {
    CallSink sink(write);
    text.write(sink);
    sink.flush();
}

}  // namespace sdim_native
