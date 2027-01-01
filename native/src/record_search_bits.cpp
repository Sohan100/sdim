// The search for the relations between records at q = 2, see record_search.hpp.
#include "record_search.hpp"

namespace sdim_native {

SearchEnd search_bits(int64_t n, const GateList& gates, const int64_t* factors, int64_t records, const SearchLimits& limits, size_t large, Isa isa,
                      Relations& out, size_t* skipped) {
    try {
        return search_rows<Bits>(n, 2, gates, factors, records, limits, large, isa, out, skipped);
    } catch (const Raised&) {     // of this file only
        throw Interrupted{};
    }
}

bool probe_bits(int64_t n, const GateList& gates, const int64_t* factors, int64_t records, int64_t most, int64_t each, int64_t some) {
    try {
        return probe_rows<Bits>(n, 2, gates, factors, records, most, each, some);
    } catch (const Raised&) {
        throw Interrupted{};
    }
}

}  // namespace sdim_native
