#include "frame_forward.hpp"

namespace sdim_native::frame_detail {

template void sample_as<Residues<uint16_t>>(const Plan&, const Table*, Residues<uint16_t>, uint64_t, uint64_t, nb::handle, bool,
                                            int64_t, int64_t, Target, Isa, const SmallFrame::ColumnReader*);

}  // namespace sdim_native::frame_detail
