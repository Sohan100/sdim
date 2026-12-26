// A decoder that predicts one shot at a time in C++, for the loop of sample_decode.cpp (docs/design/sample-and-decode.md).
#pragma once

#include <nanobind/nanobind.h>

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>

namespace sdim_native {

// Used by one thread at a time.
class ShotDecoder {
public:
    virtual ~ShotDecoder() = default;
    // Writes the prediction for a shot, each value below q, from its fired detectors in increasing order. `values` is null at
    // q = 2, where every value is 1. False if the shot is left to Python, whatever is in `out` then.
    virtual bool decode(const int64_t* detectors, const uint32_t* values, std::size_t n, int64_t* out) = 0;
    // Whether the last shot that decode() predicted had a cluster above the limit of its decoder.
    virtual bool large() const { return false; }
};

// What the loop knows of a compiled decoder. `make` gives one for each thread. The tables that it reads have to stay.
struct DecoderKind {
    int64_t q = 0, detectors = 0, observables = 0;
    std::function<std::unique_ptr<ShotDecoder>()> make;
};

// For the tables of decode_growth.cpp. False for another object.
bool growth_decoder(nanobind::handle tables, int64_t max_cells, int64_t limit, int64_t cap, DecoderKind& out);

// For a MatchShots of decode_match.cpp. False for another object.
bool match_decoder(nanobind::handle tables, DecoderKind& out);

void bind_sample_decode(nanobind::module_& m);

}  // namespace sdim_native
