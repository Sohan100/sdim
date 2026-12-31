"""Compiled class channels must revalidate edits that compare equal as dictionary keys."""
import numpy as np
import pytest

from sdim import Circuit, _backend, dem
from sdim.pauli_channel import canonical_pauli_probs


@pytest.fixture(autouse=True)
def isolated_caches(monkeypatch):
    monkeypatch.setattr(dem, "_CLASS_SPLITS", {})
    monkeypatch.setattr(dem, "_CLASS_ROWS", {})
    monkeypatch.setattr(dem, "_SHARED_COMPILE", [None])
    monkeypatch.setattr(dem, "_LAST_COMPILE", [None])


def channel(q, arity, held):
    c = Circuit(2, q)
    c.add_gate("RESET", [0, 1])
    if arity == 1:
        c.add_gate("N1", 0, pauli_probs=held)
    else:
        c.add_gate("N2", 0, 1, pauli_probs=held)
    c.add_gate("M", [0, 1])
    c.add_gate("DETECTOR", expr="rec[-2]")
    c.add_gate("LOGICAL_OBSERVABLE", expr="rec[-1]")
    return c


class Star(str):
    pass


@pytest.mark.parametrize("q", [2, 3, 65537])
@pytest.mark.parametrize("arity", [1, 2])
@pytest.mark.parametrize("bad", [("*", False), ("*", 0.0), (Star("*"), 0)])
@pytest.mark.parametrize("keep", ["splits", "rows"])
def test_warmed_class_rechecks_equal_key(q, arity, bad, keep):
    if keep == "rows" and _backend._native() is None:
        pytest.skip("only the native reader uses the rows cache")
    tail = (0, 0) if arity == 2 else ()
    key = ("*", 0) + tail
    invalid = bad + tail
    assert invalid == key and hash(invalid) == hash(key)
    held = {key: 0.0125}
    assert canonical_pauli_probs(held, q, arity) is held
    circuit = channel(q, arity, held)
    fresh = dem.DetectorErrorModel.from_circuit
    before = fresh(circuit, merge=False)
    assert before.mechanisms
    if keep == "rows":
        assert dem._CLASS_ROWS
        dem._CLASS_SPLITS.clear()
    else:
        assert dem._CLASS_SPLITS
        dem._CLASS_ROWS.clear()
    # Assignment alone would keep the original key object.
    held.clear()
    held[invalid] = 0.0125
    with pytest.raises(ValueError, match="Pauli key"):
        canonical_pauli_probs(held, q, arity)
    with pytest.raises(ValueError, match="Pauli key"):
        fresh(circuit, merge=False)
    held.clear()
    held[key] = 0.0125
    assert str(fresh(circuit, merge=False)) == str(before)


@pytest.mark.parametrize("path", ["rows", "splits"])
def test_probability_subclass_revalidated(path):
    class Mutable(float):
        current = 0.01

        def __float__(self):
            return self.current

    p = Mutable(0.01)
    table = {("*", 0): p}
    if path == "rows":
        read = dem._class_rows(3)
    else:
        def read(table, arity):
            return dem._split_of_pauli_probs(table, 3, arity, "N1")
    assert read(table, 1)
    p.current = float("nan")
    with pytest.raises(ValueError, match="finite"):
        read(table, 1)


def test_canonical_class_cache_and_non_builtin_valid_entries(monkeypatch):
    read = dem._class_rows(3)
    ordinary = {("*", 0): 0.01}
    rows = read(ordinary, 1)
    assert rows and read(ordinary.copy(), 1) is rows
    split = dem._split_of_pauli_probs(ordinary, 3, 1, "N1")
    assert split is dem._split_of_pauli_probs(ordinary.copy(), 3, 1, "N1")
    # The full validator still accepts other valid scalar types.
    assert read({("*", np.int64(0)): 0.01}, 1) == rows
    assert read({("*", 0): np.float64(0.01)}, 1) == rows
    dem._CLASS_ROWS.clear()

    def unexpected(*args, **kwargs):
        pytest.fail("ordinary keys should reuse their exact split")

    monkeypatch.setattr(dem, "_class_split", unexpected)
    assert read(ordinary.copy(), 1) == rows


@pytest.mark.parametrize("arity,table", [
    (1, {}), (1, {("*", 0): 0.01}), (1, {(0, "*"): 0.02, ("*", 0): 0.01, ("*", "*"): 0.002}),
    (2, {("∗", 0, 0, 0): 1}), (1, {"X*": 0.05}), (1, {("*", 0.0): 0.01}), (1, {("*", False): 0.01}),
    (1, {(Star("*"), 0): 0.01}), (2, {("*", 0): 0.02}), (2, {("*", 0, 0, "*"): np.float64(0.02)}),
    (1, {(0, "*"): True}), (1, {("*", 0): 2 ** 128}), (1, {(0, "*"): 0.0, ("*", np.int64(0)): 0.01}),
    (2, {(i, 0, 0, 0): i * .01 for i in range(15)}), (2, {(i, 0, 0, 0): i * .01 for i in range(16)}),
])
def test_native_class_key_matches_python(arity, table):
    native = getattr(_backend._native(), "dem_class_cache_key", None)
    if native is None:
        pytest.skip("requires the optional native class cache key")
    current = table.copy()
    result = native(current, 3, arity)
    assert result == dem._class_cache_key(current, 3, arity)
    current.clear()
    assert native(current, 3, arity) == (3, arity, ())
    assert result == dem._class_cache_key(table, 3, arity)


def test_native_class_key_never_runs_entry_hooks():
    native = getattr(_backend._native(), "dem_class_cache_key", None)
    if native is None:
        pytest.skip("requires the optional native class cache key")

    class Key(tuple):
        def __iter__(self):
            pytest.fail("inspected a tuple subclass")

    class Scalar(float):
        def __float__(self):
            pytest.fail("converted a scalar subclass")

    assert native({Key(("*", 0)): 0.01}, 3, 1) is None
    assert native({("*", 0): 0.01, (0, "*"): Scalar(0.02)}, 3, 1) is None
