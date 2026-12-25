// What the readers of a store's calls share: the texts of detectors that are sums of records, and params with a probability.
#pragma once

#include <Python.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <utility>
#include <vector>

namespace sdim_native::sum_texts {

inline uint64_t mix(uint64_t z) {
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

struct Term {       // of a detector
    int32_t row, coef;
};

// In place of a list of records whose k-th entry is k. A loop can have more of them than fit into memory.
struct AllRecords {
    int64_t count;
    size_t size() const { return static_cast<size_t>(count); }
    int32_t operator[](size_t k) const { return static_cast<int32_t>(k); }
};

// A sum such as "rec[-1] + 2*rec[-4] - rec[7]". False for anything else.
// back_steps gets how far each kept term looks back, if it says so.
template <class Records>
bool read_sum(const char* p, const char* end, int64_t q, const Records& measured, std::vector<Term>& terms,
              std::vector<int64_t>& back_steps) {
    const auto seen = static_cast<int64_t>(measured.size());
    bool first = true;
    while (true) {
        while (p < end && *p == ' ') ++p;
        int64_t sign = 1;
        if (!first || (p < end && (*p == '-' || *p == '+'))) {
            if (p >= end || (*p != '+' && *p != '-')) return false;
            sign = *p == '-' ? -1 : 1;
            ++p;
            while (p < end && *p == ' ') ++p;
        }
        first = false;
        int64_t factor = 1;
        if (p < end && *p >= '1' && *p <= '9') {
            factor = 0;
            while (p < end && *p >= '0' && *p <= '9') {
                factor = 10 * factor + (*p++ - '0');
                if (factor >= int64_t{1} << 40) return false;
            }
            while (p < end && *p == ' ') ++p;
            if (p >= end || *p++ != '*' || (p < end && *p == '*')) return false;
            while (p < end && *p == ' ') ++p;
        }
        if (end - p < 6 || std::memcmp(p, "rec[", 4) != 0) return false;
        p += 4;
        const bool back = *p == '-';
        p += back;
        if (p >= end || *p < '0' || *p > '9' || (*p == '0' && p + 1 < end && p[1] != ']')) return false;
        int64_t record = 0;
        while (p < end && *p >= '0' && *p <= '9') {
            record = 10 * record + (*p++ - '0');
            if (record > int64_t{1} << 40) return false;
        }
        if (p >= end || *p++ != ']') return false;
        if (back) {
            if (record == 0) return false;
            record = seen - record;
        }
        if (record < 0 || record >= seen) return false;
        int64_t c = factor % q;
        if (sign < 0 && c) c = q - c;
        if (c) {
            terms.push_back({measured[static_cast<size_t>(record)], static_cast<int32_t>(c)});
            if (back) back_steps.push_back(seen - record);
        }
        while (p < end && *p == ' ') ++p;
        if (p == end) return true;
    }
}

// The texts of detectors that were read, with what they gave. Each round of a circuit repeats those of the round before in
// the same order, and to compare a text is several times as fast as to read it.
class Texts {
public:
    // Before a circuit of about this many texts. What earlier circuits left stays, since most have the same texts.
    void start(int64_t texts, int64_t q) {
        int bits = 5;
        while (bits < 12 && int64_t{1} << bits < 2 * texts) ++bits;
        if (bits > slot_bits_ || q != q_ || 2 * entries_.size() > slots_.size()) {
            slot_bits_ = std::max(bits, slot_bits_);
            q_ = q;
            entries_.clear();
            slots_.assign(size_t{1} << slot_bits_, -1);
        }
        last_ = -1;
    }

    void trim() {
        if (entries_.capacity() * sizeof(Entry) > kKept) *this = Texts{};
    }

    // Reads a text as read_sum does, given the number of records before it.
    template <class Records>
    bool read(const char* text, int64_t length, int64_t q, const Records& measured, std::vector<Term>& terms) {
        const auto seen = static_cast<int64_t>(measured.size());
        int32_t found = last_ >= 0 ? entries_[static_cast<size_t>(last_)].next : -1;
        uint64_t slot = 0;
        bool known = found >= 0 && same(found, text, length);
        if (!known) {
            slot = hash(text, length);
            found = slots_[slot];
            known = found >= 0 && same(found, text, length);
        }
        if (known) {
            if (last_ >= 0) entries_[static_cast<size_t>(last_)].next = found;
            last_ = found;
            const Entry& entry = entries_[static_cast<size_t>(found)];
            if (entry.most > seen) return false;
            const size_t old = terms.size(), n = static_cast<size_t>(entry.n);
            terms.resize(old + n);
            Term* to = terms.data() + old;
            for (size_t k = 0; k < n; ++k) to[k] = {measured[static_cast<size_t>(seen - entry.back[k])], entry.coef[k]};
            return true;
        }
        const size_t old = terms.size();
        back_.clear();
        if (!read_sum(text, text + length, q, measured, terms, back_)) return false;
        const size_t n = terms.size() - old;
        if (back_.size() != n || n > kTerms || length > kText || entries_.size() >= kEntries) {
            last_ = -1;
            return true;
        }
        Entry entry;
        std::memcpy(entry.text, text, static_cast<size_t>(length));
        entry.length = static_cast<int32_t>(length);
        entry.n = static_cast<int32_t>(n);
        for (size_t k = 0; k < n; ++k) {
            entry.back[k] = static_cast<int32_t>(back_[k]);
            entry.coef[k] = terms[old + k].coef;
            entry.most = std::max(entry.most, entry.back[k]);
        }
        const auto made = static_cast<int32_t>(entries_.size());
        entries_.push_back(entry);
        slots_[slot] = made;
        if (last_ >= 0) entries_[static_cast<size_t>(last_)].next = made;
        last_ = made;
        return true;
    }

private:
    static constexpr size_t kTerms = 4, kEntries = 1 << 14, kKept = size_t{1} << 19;     // the last one in bytes
    static constexpr int64_t kText = 64;
    struct Entry {
        char text[kText];
        int32_t length;
        int32_t next = -1;          // the entry that came after it the last time
        int32_t n, most = 0;        // terms, and how far the longest one looks back
        int32_t back[kTerms];
        int32_t coef[kTerms];
    };

    bool same(int32_t i, const char* text, int64_t length) const {
        const Entry& entry = entries_[static_cast<size_t>(i)];
        return entry.length == length && (length == 0 || std::memcmp(entry.text, text, static_cast<size_t>(length)) == 0);
    }
    uint64_t hash(const char* text, int64_t length) const {
        uint64_t h = static_cast<uint64_t>(length), part = 0;
        int64_t i = 0;
        for (; i + 8 <= length; i += 8) {
            std::memcpy(&part, text + i, 8);
            h = mix(h ^ part);
        }
        part = 0;
        if (i < length) std::memcpy(&part, text + i, static_cast<size_t>(length - i));     // an empty text can be null
        return mix(h ^ part) >> (64 - slot_bits_);
    }

    std::vector<Entry> entries_;
    int slot_bits_ = 0;
    int64_t q_ = 0;
    std::vector<int32_t> slots_;
    std::vector<int64_t> back_;
    int32_t last_ = -1;
};

// Whether params are a float, or a string and a float in either order, as a value of the store or as the dict of a row that
// somebody has read. The store keeps the string alive.
inline bool read_value(PyObject* keys, PyObject* value, PyObject*& text, uint64_t& bits) {
    PyObject* parts[2] = {value, nullptr};
    Py_ssize_t n = 1;
    if (PyDict_CheckExact(value)) {
        n = PyDict_GET_SIZE(value);
        if (n < 1 || n > 2 || PyTuple_GET_SIZE(keys) != n) return false;
        Py_ssize_t at = 0;
        PyObject* key;
        for (Py_ssize_t i = 0; PyDict_Next(value, &at, &key, &parts[i]); ++i) {
            if (key != PyTuple_GET_ITEM(keys, i)) return false;
        }
    } else if (PyTuple_CheckExact(value) && PyTuple_GET_SIZE(value) == 2) {
        n = 2;
        parts[0] = PyTuple_GET_ITEM(value, 0);
        parts[1] = PyTuple_GET_ITEM(value, 1);
    }
    if (n == 2) {
        if (PyUnicode_CheckExact(parts[1])) std::swap(parts[0], parts[1]);      // the float came first
        if (!PyUnicode_CheckExact(parts[0])) return false;
        text = parts[0];
    }
    value = parts[n - 1];
    if (!PyFloat_CheckExact(value)) return false;
    const double x = PyFloat_AS_DOUBLE(value);
    std::memcpy(&bits, &x, 8);
    return true;
}

}  // namespace sdim_native::sum_texts
