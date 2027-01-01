#include "frame_forward.hpp"

namespace sdim_native::frame_detail {

template void sample_one<Residues<uint32_t>>(const Plan&, Residues<uint32_t>, uint64_t, uint64_t, nb::handle, bool, const Target&, Isa);
template void sample_as<Residues<uint32_t>>(const Plan&, const Table*, Residues<uint32_t>, uint64_t, uint64_t, nb::handle, bool,
                                            int64_t, int64_t, Target, Isa, const SmallFrame::ColumnReader*);

}  // namespace sdim_native::frame_detail
