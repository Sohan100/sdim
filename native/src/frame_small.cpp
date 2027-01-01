// Calls of the forward frame sampler for a few shots: from the store of a new circuit, or from a plan that is kept, to the
// finished rows, in one call from Python.
//
// The rows, the plan and the draw from NumPy's generator are those of the longer way through sdim._frame_forward.
#include "frame_small.hpp"

#include "circuit_store.hpp"
#include "compile.hpp"
#include "frame_counts.hpp"
#include "numpy_out.hpp"
#include "output_pool.hpp"

#include <nanobind/nanobind.h>
#include <nanobind/stl/string.h>

#include <cstdint>
#include <string>

namespace nb = nanobind;
using namespace nb::literals;

namespace sdim_native {
namespace {

// What stays the same from call to call.
class SmallCalls {
public:
    // rate_of and slow_count: sdim._frame_forward._plain_rate and _slow_count. The three limits are those of
    // FrameForward.prepare. bit_generator is sdim._frame_forward._small_generator, and large(shape, dtype) makes an array
    // of output_pool::kMinBytes or more.
    SmallCalls(const std::string& isa, nb::object rate_of, nb::object slow_count, int64_t least_events, int64_t most_work,
               int64_t most_events, nb::object bit_generator, nb::object large)
        : rate_of_(std::move(rate_of)), slow_count_(std::move(slow_count)), least_events_(least_events), most_work_(most_work),
          most_events_(most_events), bit_generator_(std::move(bit_generator)), large_(std::move(large)),
          lock_(nb::steal(PyUnicode_InternFromString("lock"))), acquire_(nb::steal(PyUnicode_InternFromString("acquire"))),
          release_(nb::steal(PyUnicode_InternFromString("release"))), capsule_(nb::steal(PyUnicode_InternFromString("capsule"))),
          itemsize_(nb::steal(PyUnicode_InternFromString("itemsize"))) {
        if (!isa_from_name(isa, isa_) || !isa_supported(isa_)) throw nb::value_error("SmallCalls: no such instruction set");
        if (!lock_ || !acquire_ || !release_ || !capsule_ || !itemsize_) throw nb::python_error();
    }

    // The first shots of a new circuit, whose store has no pending calls: (the FrameForward, the rows of the store that it
    // read, detectors, observables, the expected events of a shot). An int says that this way cannot read the circuit, with the
    // meaning of FrameForward.read_plain, or -1 for a store that has changed. Nothing has been drawn then.
    nb::object first(nb::handle store, int64_t n, int64_t q, int64_t per_word, int64_t fill_width, nb::handle factor_of,
                     int64_t shots, nb::handle dtype, bool packed) const {
        check_store(store);
        SmallFrame* frame = nullptr;
        nb::object plan = new_small_frame(n, q, frame);
        int64_t rows = 0;
        {
            const Reader reader(*this, store);
            const nb::handle pending = store_slot(store.ptr(), store_slots.pending);
            if (store_slot(store.ptr(), store_slots.closed) != Py_False || store_slot(store.ptr(), store_slots.folded) != Py_False ||
                !PyList_CheckExact(pending.ptr()) ||
                PyList_GET_SIZE(pending.ptr())) {
                return nb::int_(-1);
            }
            const int found = frame->read_plain(store, rate_of_, factor_of);
            if (found != 1) return nb::int_(found);
            StoreView view;
            if (!view.read(store.ptr())) throw nb::python_error();
            rows = view.count;
        }
        const double expected = frame->prepare(per_word, fill_width, least_events_, most_work_, most_events_, slow_count_);
        nb::object det, obs;
        draw(*frame, shots, dtype, packed, false, det, obs);
        return nb::make_tuple(plan, rows, det, obs, expected);
    }

    // The same for a plan that is there: (detectors, observables).
    nb::object again(nb::handle plan, int64_t shots, nb::handle dtype, bool packed, bool from_table) const {
        const SmallFrame* frame = small_frame_of(plan);
        if (frame == nullptr) throw nb::type_error("SmallCalls: not a FrameForward");
        nb::object det, obs;
        draw(*frame, shots, dtype, packed, from_table, det, obs);
        return nb::make_tuple(det, obs);
    }

    uint64_t next_seed() const { return seed(); }

    // For the garbage collector: the functions refer to their module, and that keeps this object.
    static int traverse(PyObject* self, visitproc visit, void* arg) {
        Py_VISIT(Py_TYPE(self));
        if (!nb::inst_ready(self)) return 0;
        const auto* own = nb::inst_ptr<SmallCalls>(self);
        for (const nb::object* held : {&own->rate_of_, &own->slow_count_, &own->bit_generator_, &own->large_}) Py_VISIT(held->ptr());
        return 0;
    }
    static int clear(PyObject* self) {
        auto* own = nb::inst_ptr<SmallCalls>(self);
        for (nb::object* held : {&own->rate_of_, &own->slow_count_, &own->bit_generator_, &own->large_}) held->reset();
        return 0;
    }

private:
    // What sdim.circuit._OperationStore.held does: its lock, and one more reader.
    class Reader {
    public:
        Reader(const SmallCalls& names, nb::handle store) : names_(names), store_(store) {
            lock_ = checked(PyObject_GetAttr(store.ptr(), names.lock_.ptr()));
            checked(PyObject_CallMethodNoArgs(lock_.ptr(), names.acquire_.ptr()));
            count(1);
        }
        ~Reader() {
            nb::error_scope kept;
            count(-1);
            Py_XDECREF(PyObject_CallMethodNoArgs(lock_.ptr(), names_.release_.ptr()));
            PyErr_Clear();
        }
        Reader(const Reader&) = delete;
        Reader& operator=(const Reader&) = delete;

    private:
        void count(long by) const {
            PyObject*& readers = store_slot(store_.ptr(), store_slots.readers);
            PyObject* before = readers;
            readers = PyLong_FromLong(PyLong_AsLong(before) + by);      // small ints, which always exist
            Py_DECREF(before);
        }
        const SmallCalls& names_;
        nb::handle store_;
        nb::object lock_;
    };

    void draw(const SmallFrame& frame, int64_t shots, nb::handle dtype, bool packed, bool from_table, nb::object& det,
              nb::object& obs) const {
        int64_t detectors, observables, q;
        if (!frame.sizes(detectors, observables, q) || shots < 1) throw nb::value_error("SmallCalls: there is no plan or no shot");
        uint64_t start, gamma;
        stream_key_of(seed(), start, gamma);
        const int item = packed ? 1 : item_size(dtype);
        auto& np = numpy_out_detail::numpy();
        // u8 is there only after ok(), which a call before this one need not have made.
        const nb::object type = !packed ? nb::borrow(dtype) : np.ok() ? nb::borrow(np.u8) : nb::object(nb::module_::import_("numpy").attr("dtype")("uint8"));
        if (packed) {
            detectors = (detectors + 7) / 8;
            observables = (observables + 7) / 8;
        }
        uint8_t *to_det, *to_obs;
        det = output(shots, detectors, type, item, to_det);
        obs = output(shots, observables, type, item, to_obs);
        frame.draw(start, gamma, shots, to_det, to_obs, packed ? 0 : item, isa_, from_table);
    }

    // The next 64 bits of NumPy's global generator, which are what np.random.randint(0, 2**64, dtype=np.uint64) gives.
    uint64_t seed() const {
        struct BitGen {     // numpy/random/bitgen.h
            void* state;
            uint64_t (*next_uint64)(void*);
        };
        const nb::object generator = checked(PyObject_CallNoArgs(bit_generator_.ptr()));
        if (PyLong_Check(generator.ptr())) {        // numpy.random is not loaded: the bits are already drawn
            const uint64_t given = PyLong_AsUnsignedLongLong(generator.ptr());
            if (PyErr_Occurred()) throw nb::python_error();
            return given;
        }
        const nb::object lock = checked(PyObject_GetAttr(generator.ptr(), lock_.ptr()));
        const nb::object capsule = checked(PyObject_GetAttr(generator.ptr(), capsule_.ptr()));
        const auto* bits = static_cast<const BitGen*>(PyCapsule_GetPointer(capsule.ptr(), "BitGenerator"));
        if (bits == nullptr) throw nb::python_error();
        checked(PyObject_CallMethodNoArgs(lock.ptr(), acquire_.ptr()));
        const uint64_t drawn = bits->next_uint64(bits->state);
        checked(PyObject_CallMethodNoArgs(lock.ptr(), release_.ptr()));
        return drawn;
    }

    int item_size(nb::handle dtype) const {
        auto& np = numpy_out_detail::numpy();
        if (np.ok()) {
            if (dtype.ptr() == np.u8) return 1;
            if (dtype.ptr() == np.i64) return 8;
        }
        const auto size = nb::cast<int>(checked(PyObject_GetAttr(dtype.ptr(), itemsize_.ptr())));
        if (size != 1 && size != 2 && size != 4 && size != 8) throw nb::value_error("SmallCalls: the dtype is not an integer");
        return size;
    }

    nb::object output(int64_t rows, int64_t columns, nb::handle dtype, int item, uint8_t*& data) const {
        auto& np = numpy_out_detail::numpy();
        void* at = nullptr;
        nb::object made;
        if (np.ok() && static_cast<size_t>(rows) * static_cast<size_t>(columns) * static_cast<size_t>(item) < output_pool::kMinBytes) {
            made = checked(np.empty(dtype.ptr(), 2, static_cast<size_t>(rows), static_cast<size_t>(columns), at));
        } else {
            made = large_(nb::make_tuple(rows, columns), dtype);
            Py_buffer view;
            if (PyObject_GetBuffer(made.ptr(), &view, PyBUF_WRITABLE | PyBUF_C_CONTIGUOUS) != 0) throw nb::python_error();
            at = view.buf;
            PyBuffer_Release(&view);
        }
        data = static_cast<uint8_t*>(at);
        return made;
    }

    static nb::object checked(PyObject* made) {
        if (made == nullptr) throw nb::python_error();
        return nb::steal(made);
    }

    Isa isa_ = Isa::scalar;
    nb::object rate_of_, slow_count_;
    int64_t least_events_, most_work_, most_events_;
    nb::object bit_generator_, large_;
    nb::object lock_, acquire_, release_, capsule_, itemsize_;      // names
};

}  // namespace

void bind_frame_small(nb::module_& m) {
    static PyType_Slot slots[] = {{Py_tp_traverse, reinterpret_cast<void*>(&SmallCalls::traverse)},
                                  {Py_tp_clear, reinterpret_cast<void*>(&SmallCalls::clear)},
                                  {0, nullptr}};
    m.def("kept_count", [](double mean, uint64_t u) { return KeptCounts::count(mean, u, false); });
    nb::class_<SmallCalls>(m, "SmallCalls", nb::type_slots(slots))
        .def(nb::init<const std::string&, nb::object, nb::object, int64_t, int64_t, int64_t, nb::object, nb::object>())
        .def("first", &SmallCalls::first)
        .def("again", &SmallCalls::again)
        .def("_seed", &SmallCalls::next_seed);
}

}  // namespace sdim_native
