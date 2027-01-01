// The shots of a magic model of any size.
#pragma once

#include <nanobind/nanobind.h>

#include <array>
#include <cstdint>
#include <span>
#include <string>

namespace sdim_geo { struct Tables; }

namespace sdim_native {

// A compiled circuit has the entries of a ShotWalk already. These views are
// borrowed for construction only, so the walk can outlive its compiler.
struct TGateRows {
    int64_t q, nd, width, gauges;
    std::array<std::span<const int64_t>, 14> axes;
    std::span<const int64_t> ptr, info, always;
    std::span<const double> pmax, keep;
    std::span<const int32_t> pack;
};

const sdim_geo::Tables& walk_logs();
nanobind::object t_gate_walk(const TGateRows& rows, const std::string& isa);
void t_gate_rows(nanobind::handle walk, const uint64_t* states, int64_t n, uint8_t* det, uint8_t* obs, int item);

void register_magic_shots(nanobind::module_& m);

}  // namespace sdim_native
