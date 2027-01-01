// What the stages of a compile take and return: views of int64, bool or double values, and vectors.  A stage is a C++
// function that knows no Python.  `bound<&stage>` is the same function for Python, with NumPy arrays.  Private.
#pragma once
#include "numpy_out.hpp"
#include "small_blocks.hpp"

#include <array>
#include <cstdint>
#include <memory>
#include <optional>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

namespace sdim_native {

// A one-dimensional array of someone else, with the names of nb::ndarray. One that comes from Python stays held.
// Given is the type of the values in Python, and a tag may be as_given.
template <typename T, typename Given = T, typename... Tags>
class View {
public:
    using Array = nanobind::ndarray<const Given, nanobind::ndim<1>, nanobind::c_contig, nanobind::device::cpu, Tags...>;
    View() = default;
    View(const T* data, size_t size) : data_(data), size_(size) {}
    template <typename Kept>
    View(const std::vector<T, Kept>& a) : View(a.data(), a.size()) {}   // NOLINT: a vector is given as it is
    template <typename Kept>
    View(std::vector<T, Kept>&&) = delete;
    // The other view stays the one that holds the array.
    template <typename... Others>
    View(const View<T, Given, Others...>& a) : View(a.data(), a.shape(0)) {}   // NOLINT
    View(const Array& a) : data_(reinterpret_cast<const T*>(a.data())), size_(a.shape(0)), held_(a) {}      // NOLINT
    size_t shape(int) const { return size_; }
    const T* data() const { return data_; }
    const T& operator()(size_t i) const { return data_[i]; }

private:
    const T* data_ = nullptr;
    size_t size_ = 0;
    Array held_;
};

// The results of a stage, or nothing for input that it does not take.
template <typename... T>
using Made = std::optional<std::tuple<T...>>;
using Flag8 = std::vector<uint8_t>;     // 0 and 1, a bool array for Python
using Flags = View<uint8_t, bool>;
using Floats = View<double>;

inline nanobind::object python_value(Ints&& x) {
    auto kept = std::make_unique<Ints>(std::move(x));
    Ints& values = *kept;
    const nanobind::capsule owner(kept.get(), [](void* p) noexcept { delete static_cast<Ints*>(p); });
    kept.release();
    return numpy_wrap<int64_t>(values.data(), values.size(), 0, owner);
}
inline nanobind::object python_value(std::vector<double>&& x) { return numpy_array(std::move(x)); }
inline nanobind::object python_value(Flag8&& x) { return numpy_bools(std::move(x)); }
inline nanobind::object python_value(nanobind::object&& x) { return std::move(x); }
inline nanobind::object python_value(int64_t x) { return nanobind::int_(x); }
inline nanobind::object python_value(bool x) { return nanobind::bool_(x); }
template <typename All>
nanobind::object python_tuple(All&& x) {
    return std::apply([](auto&&... one) -> nanobind::object {
        nanobind::object all[] = {python_value(std::move(one))...};     // in this order
        nanobind::object made = nanobind::steal(PyTuple_New(sizeof...(one)));
        if (!made.is_valid()) throw nanobind::python_error();
        Py_ssize_t i = 0;
        for (nanobind::object& o : all) PyTuple_SET_ITEM(made.ptr(), i++, o.release().ptr());
        return made;
    }, std::forward<All>(x));
}
template <typename... T>
nanobind::object python_value(std::tuple<T...>&& x) { return python_tuple(std::move(x)); }
template <size_t N>
nanobind::object python_value(std::array<Ints, N>&& x) { return python_tuple(std::move(x)); }
template <typename T>
nanobind::object python_value(std::optional<T>&& x) {
    return x ? python_value(std::move(*x)) : nanobind::none();
}

// A Python object that deletes *x with itself.
template <typename T>
nanobind::object owned_by_python(std::unique_ptr<T> x) {
    nanobind::capsule owner(x.get(), [](void* p) noexcept { delete static_cast<T*>(p); });
    x.release();
    return owner;
}

// The arrays of an object that C++ keeps, for Python: a copy of a small one, and a large one itself, which then
// keeps the object.
class Lent {
public:
    // `owner` is the Python object that holds what the arrays show.
    explicit Lent(nanobind::object owner) : owner_(std::move(owner)) {}

    template <typename T, typename Kept>
    nanobind::object operator()(const std::vector<T, Kept>& x, size_t rows, size_t cols = 0) const {
        return numpy_wrap<T>(const_cast<T*>(x.data()), rows, cols, owner_);
    }
    template <typename T, typename Kept>
    nanobind::object operator()(const std::vector<T, Kept>& x) const { return (*this)(x, x.size()); }
    nanobind::object operator()(const Flag8& x) const {
        return numpy_wrap<bool>(reinterpret_cast<bool*>(const_cast<uint8_t*>(x.data())), x.size(), 0, owner_);
    }
    nanobind::object operator()(int64_t x) const { return nanobind::int_(x); }
    nanobind::object operator()(const nanobind::object& x) const { return x; }
    template <typename... T>
    nanobind::object operator()(const std::tuple<T...>& x) const {
        return std::apply([this](const auto&... one) { return python_tuple(std::tuple((*this)(one)...)); }, x);
    }
    template <size_t N>
    nanobind::object operator()(const std::array<Ints, N>& x) const {
        return std::apply([this](const auto&... one) { return python_tuple(std::tuple((*this)(one)...)); }, x);
    }

private:
    nanobind::object owner_;
};

template <auto Stage>
struct Bound;
template <typename R, typename... A, R (*Stage)(A...)>
struct Bound<Stage> {
    static nanobind::object call(A... a) { return python_value(Stage(std::forward<A>(a)...)); }
};
template <auto Stage>
constexpr auto bound = &Bound<Stage>::call;

}  // namespace sdim_native

namespace nanobind::detail {
// A View argument takes what its nb::ndarray takes.
template <typename T, typename Given, typename... Tags>
struct type_caster<sdim_native::View<T, Given, Tags...>> {
    using Value = sdim_native::View<T, Given, Tags...>;
    using Array = typename Value::Array;
    static constexpr auto Name = make_caster<Array>::Name;
    template <typename>
    using Cast = Value;
    template <typename>
    static constexpr bool can_cast() { return true; }

    bool from_python(handle src, uint8_t flags, cleanup_list* cleanup) noexcept { return array_.from_python(src, flags, cleanup); }
    explicit operator Value() { return Value(static_cast<Array&>(array_)); }

private:
    make_caster<Array> array_;
};
}  // namespace nanobind::detail
