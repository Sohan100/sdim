"""A dtype conversion can change a circuit before a cached sampling plan is reused."""
import numpy as np
import pytest

from sdim import Circuit, Program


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
