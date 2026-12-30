"""A dtype conversion can change a circuit before a cached sampling plan is reused."""
import numpy as np
import pytest

from sdim import Circuit, Program, _backend, _measurement_records


@pytest.mark.parametrize("argument", ["instance", "str"])
@pytest.mark.parametrize("warm", [False, True])
@pytest.mark.parametrize("packed", [False, True])
def test_measurement_added_by_dtype_conversion_is_in_the_current_draw(argument, warm, packed):
    c = Circuit(1, 2)
    c.add_gate("M", [0])
    p = Program(c)
    if warm:
        assert p.sample_measurements(3, dtype="auto", bit_packed=packed).tolist() == [[0]] * 3
    edits = []

    def append_result():
        if not edits:
            c.add_gate("X", 0)
            c.add_gate("M", 0)
        edits.append(1)

    class Label(str):
        def __eq__(self, other):
            append_result()
            return super().__eq__(other)

    class Argument:
        @property
        def dtype(self):
            append_result()
            return np.dtype(np.uint8)

    value = Label("auto") if argument == "str" else Argument()
    rows = p.sample_measurements(3, dtype=value, bit_packed=packed)
    assert edits == [1]
    assert rows.dtype == np.uint8
    assert rows.tolist() == ([[2]] if packed else [[0, 1]]) * 3
    assert p.sample_measurements(1, dtype="auto").tolist() == [[0, 1]]


@pytest.mark.skipif(not _backend.native_available(), reason="needs the extension")
@pytest.mark.parametrize("q", [2, 3, 7])
def test_any_dtype_object_takes_the_short_way(q):
    c = Circuit(2, q)
    c.add_gate("H", 0)
    c.add_gate("M", [0, 1])
    p = Program(c)
    p.sample_measurements(3)
    calls = _measurement_records.next_calls()
    for kind in (np.int8, np.int16, np.uint32, np.longlong, np.dtype("i2", metadata={"a": 1})):
        rows = calls.next(p, 3, np.dtype(kind), False, True, False)
        assert rows is not None and rows.dtype == np.dtype(kind) and rows.shape == (3, 2)
    for wrong in (">i8", np.float64, "V4"):
        with pytest.raises(ValueError, match="dtype"):
            p.sample_measurements(3, dtype=np.dtype(wrong))
