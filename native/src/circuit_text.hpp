// The text of a circuit with its loops: sdim.stim_io's to_stim and sdim.circuit_io's write_circuit.
#pragma once

#include "circuit_store.hpp"

#include <nanobind/nanobind.h>

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace sdim_native {

// Where the pieces of a text go.
class TextSink {
public:
    virtual ~TextSink() = default;
    virtual void append(const char* data, std::size_t size) = 0;
    // The same bytes `times` times. They are not part of what the sink holds.
    virtual void repeat(const char* data, std::size_t size, std::int64_t times) = 0;
};

// Lines of text, with loops held as the lines of one round and a count. What stands in a round is written into it
// once. Only a record counted from the start of the circuit and the coordinates of a detector change by round, and
// are written per round.
class LoopText {
public:
    // A run of fixed text; a record, written as its number less the records before it; the place of a detector's
    // coordinates; or a loop, followed by the pieces of its body.
    enum Kind : std::uint8_t { kText, kRecord, kCoordinates, kLoop };
    struct Piece {
        Kind kind;
        bool uniform = true;            // of a loop: all rounds have the same text
        std::int64_t at = 0;            // text: where it starts in pool; record: its number; loop: the rounds
        std::int64_t size = 0;          // text: its bytes; loop: the pieces of its body
        std::int64_t records = 0;       // the measurements in it, for a loop those of one round
        std::int64_t detectors = 0;     // the detectors, counted in the same way
    };

    std::string pool;                   // add text at the end of it, whole lines before open_loop and close_loop
    std::vector<Piece> pieces;
    nanobind::object coordinates;       // per detector a tuple or list of numbers, or None

    // The records and detectors before this place, in the first round of the loops around it.
    std::int64_t records = 0, detectors = 0;

    void add_record(std::int64_t number);
    void add_coordinates();
    void open_loop(std::int64_t times);
    void close_loop();
    std::size_t depth() const { return open_.size(); }
    void finish();
    // Replaces parts of the pool, given in order. Every part is inside one piece. After finish().
    struct Change { std::int64_t from, to; std::string text; };
    void replace(const std::vector<Change>& changes);

    // The whole text, with the loops written out.
    void write(TextSink& sink) const;
    // With loops whose rounds have one text as "REPEAT n {" blocks, indented by four spaces.
    void write_blocks(TextSink& sink) const;
    // Bytes of these pieces with their loops written out, the changing parts left out. -1 for too many.
    std::int64_t bytes(std::size_t from, std::size_t to) const;

private:
    void close_text();
    void write_pieces(TextSink& sink, std::size_t from, std::size_t to, std::int64_t& seen, std::int64_t& detector,
                      bool blocks) const;
    void write_block(TextSink& sink, std::size_t loop, int depth) const;
    struct Open { std::size_t piece; std::int64_t records, detectors; };
    std::vector<Open> open_;
    std::size_t text_from_ = 0;
    std::int64_t text_records_ = 0, text_detectors_ = 0;
};

void append_number(std::string& out, long long value);
// repr(value) of a Python float. False without memory for it.
bool append_float(std::string& out, double value);

// "(1, 2.5)", or nothing for a detector without coordinates. sdim.stim_io._coords_text writes the same.
void append_place(std::string& out, PyObject* list, std::int64_t detector);

// A str of the text with its loops written out (or as blocks), made in place.
nanobind::object text_str(const LoopText& text, bool blocks);
// Gives the text to write(memoryview) in pieces of about a megabyte.
void text_to(const LoopText& text, nanobind::handle write);

}  // namespace sdim_native
