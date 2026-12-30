"""Changing a live class table during validation cannot poison a later call on the old entries."""
import pytest

from sdim import dem


@pytest.mark.parametrize("path", ["rows", "splits"])
def test_mutation_during_class_cache_miss(path, monkeypatch):
    monkeypatch.setattr(dem, "_CLASS_ROWS", {})
    monkeypatch.setattr(dem, "_CLASS_SPLITS", {})
    held = {("*", 0): 0.01}
    expected = dem._table_of_pauli_probs(held, 3, 1, "N1")
    if path == "rows":
        expected = tuple((dem._CLASS_CODE_NAMES[code], code, float(pi)) for code, pi in expected)
        read = dem._class_rows(3)
        target = "_split_of_pauli_probs"
    else:
        def read(table, arity):
            return dem._split_of_pauli_probs(table, 3, arity, "N1")

        target = "_table_of_pauli_probs"
    original = getattr(dem, target)

    def change_then_read(table, *args):
        table["*", 0] = 0.02
        return original(table, *args)

    with monkeypatch.context() as m:
        m.setattr(dem, target, change_then_read)
        changed = read(held, 1)
        assert changed != expected
    assert read(held, 1) == changed
    held["*", 0] = 0.01
    assert read(held, 1) == expected
