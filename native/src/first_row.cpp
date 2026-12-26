// The random outcomes of the tableau shot that makes the first row of a call for a dense circuit
// (docs/design/measurement-records.md, "The first row").
#include "compile.hpp"
#include "symbol_draws.hpp"

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>

#include <cstdint>
#include <memory>
#include <vector>

namespace nb = nanobind;
using namespace nb::literals;

namespace sdim_native {
namespace {

using In = nb::ndarray<const int64_t, nb::ndim<1>, nb::c_contig, nb::device::cpu>;

// The random outcomes of shot 0 of a seed, each less the next number of a list.
class ShiftedDraws {
public:
    ShiftedDraws(int64_t q, uint64_t seed, const In& less)
        : q_(checked(q)), less_(less.data(), less.data() + less.shape(0)) {
        for (const int64_t x : less_) {
            if (x < 0 || x >= q) throw nb::value_error("a number outside 0 .. q - 1");
        }
        from_ = std::make_unique<SymbolDraws>(static_cast<uint32_t>(q), seed, 0);
    }

    int64_t next() {
        const int64_t less = at_ < less_.size() ? less_[at_++] : 0, x = int64_t{from_->next()} - less;
        return x < 0 ? x + q_ : x;
    }

private:
    static int64_t checked(int64_t q) {
        if (q < 2 || q >= int64_t{1} << 31) throw nb::value_error("q out of range");
        return q;
    }

    int64_t q_;
    std::vector<int64_t> less_;
    size_t at_ = 0;
    std::unique_ptr<SymbolDraws> from_;
};

}  // namespace

void bind_first_row(nb::module_& m) {
    nb::class_<ShiftedDraws>(m, "_ShiftedDraws", "The random outcomes of shot 0 of a seed, each less the next number of a list.")
        .def(nb::init<int64_t, uint64_t, const In&>(), "q"_a, "seed"_a, "less"_a)
        .def("next", [](ShiftedDraws& self, nb::handle) { return self.next(); }, "bits"_a = nb::none(),
             "The next outcome. It takes the argument of random.getrandbits and does not read it.");
}

}  // namespace sdim_native
