// The kernel of record_shifts.cpp, once for each instruction set, with SDIM_SHIFT_TARGET and the operations V of a vector.
template <class V, class T>
SDIM_SHIFT_TARGET const T* run_shifts(const ShiftStep* step, const uint32_t* ends, size_t words, const T* constants, const uint8_t* constant,
                                      const T* det, int64_t detectors, const T* fill, T* room, uint64_t q) {
    constexpr int64_t L = V::kLanes;
    // The first and the last detectors with room beside them, since a step can begin before the first or end after the last.
    T *const head = room, *const tail = room + 2 * L, *const row = room + 5 * L;
    const auto modulus = V::all(static_cast<T>(q));
    V::store(head, V::zero());
    V::store(tail + L, V::zero());
    if (det) {
        V::store(head + L, V::load(det));
        V::store(tail, V::load(det + detectors - L));
    }
    V::store(row - L, V::zero());
    const ShiftStep* const first = step;
    for (size_t w = 0; w < words; ++w) {
        T* const to = row + w * L;
        auto v = constant[w] ? V::load(constants + w * L) : V::zero();
        for (const ShiftStep* const end = first + ends[w]; step != end; ++step) {
            const T* from = nullptr;
            switch (step->from) {
                case ShiftStep::det: from = det; break;
                case ShiftStep::det_head: from = head; break;
                case ShiftStep::det_tail: from = tail; break;
                case ShiftStep::fill: from = fill; break;
                case ShiftStep::row: from = row; break;
                case ShiftStep::within:
                    V::store(to, v);
                    from = row;
                    break;
                case ShiftStep::one: {
                    V::store(to, v);
                    T& sum = to[std::countr_zero(step->mask)];
                    sum = static_cast<T>((sum + uint64_t{step->factor} * row[step->at]) % q);
                    v = V::load(to);
                    continue;
                }
            }
            if (step->from <= ShiftStep::det_tail && !det) continue;
            const auto x = V::masked(from + step->at, step->mask);
            v = step->minus ? V::subtract(v, x, modulus) : V::add(v, x, modulus);
        }
        V::store(to, v);
    }
    return row;
}
