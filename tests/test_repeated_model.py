"""The public flat DEM of a repeated circuit, compared with the walk through all its rows."""
import gc
import random
import weakref
from unittest.mock import patch

import pytest

from sdim import Circuit, _backend, dem
from sdim.circuit import operations_of
from sdim.dem import DetectorErrorModel
from sdim.stim_io import from_stim

from .test_core_errors import _same_mechanisms
from .test_dem_fast_paths import _assert_same_model


def _memory(q, seed):
    rng = random.Random(seed)
    head, body, tail = (Circuit(2, q) for _ in range(3))
    head.add_gate("M", [0, 1])
    for _ in range(rng.randrange(1, 4)):
        a = rng.randrange(2)
        body.add_gate("N1", a, noise_channel=rng.choice("fdp"), prob=rng.random() / 8)
        body.add_gate("N2", a, 1 - a, prob=0.01)
        body.add_gate(rng.choice(["CNOT", "CNOT_INV", "SWAP"]), a, 1 - a)
    body.add_gate("M", [0, 1])
    body.add_gate("DETECTOR", expr="rec[-1] - rec[-3]")
    body.add_gate("DETECTOR", expr="rec[-2] - rec[-4]")
    tail.add_gate("LOGICAL_OBSERVABLE", expr="rec[-1]", **({"label": "final"} if seed & 1 else {}))
    if seed & 2:
        body = body * 3 + body
    return head + body * rng.randint(7, 17) + tail


@pytest.mark.parametrize("q", [2, 3, 4, 5])
@pytest.mark.parametrize("seed", range(4))
@pytest.mark.parametrize("merge", [False, True])
def test_repeated_model_matches_flat(q, seed, merge):
    circuit = _memory(q, seed)
    build = DetectorErrorModel.from_circuit
    with patch.object(dem, "_SHARE_COMPILES", False):
        flat = build(_memory(q, seed), merge=merge, check_dimension_prime=q != 4)
    with patch.object(dem, "_walk_columns", wraps=dem._walk_columns) as walk:
        for _ in range(3):
            actual = build(circuit, merge=merge, check_dimension_prime=q != 4)
            assert not actual.approximate
            _same_mechanisms(actual, flat)
            _assert_same_model(actual, flat)
        if _backend.native_available() and q != 4 and not seed & 1:
            assert walk.call_count == 2
    if q == 4:
        with pytest.raises(ValueError, match="prime dimension"):
            build(circuit, merge=merge)


def _text():
    return from_stim("REPEAT 31 {\nR 0\nX_ERROR(0.125) 0\nX_ERROR(0.0625) 0\nM 0\nDETECTOR rec[-1]\n}\n")


def test_repeated_model_fresh_results():
    if not _backend.native_available():
        pytest.skip("needs the native loop store")
    c = _text()
    build = DetectorErrorModel.from_circuit
    with patch.object(dem, "_SHARE_COMPILES", False):
        flat = build(_text())
    with patch.object(dem, "_walk_columns", wraps=dem._walk_columns) as walk:
        build(c)
        a, b = build(c), build(c)
        assert walk.call_count == 2
    a.mechanisms[0].probability = 0.0
    a.mechanisms[0].generators[0].clear()
    a.mechanisms.pop()
    a.detector_labels[0] = "changed"
    _assert_same_model(b, flat)
    _assert_same_model(build(c), flat)
    assert len(build(c, merge=False).mechanisms) == 62
    _assert_same_model(build(c), flat)
    c.add_gate("DETECTOR", expr="rec[-1]")
    assert build(c).num_detectors == 32
    _assert_same_model(b, flat)


def test_repeated_model_fallback():
    build = DetectorErrorModel.from_circuit
    with patch.object(dem, "_SHARE_COMPILES", False):
        flat = build(_text())
    c = _text()
    with patch.object(dem, "_walk_columns", return_value=None):
        _assert_same_model(build(c), flat)
    build(c)
    build(c)
    with _backend._without_native(), patch.object(dem, "_walk_columns", side_effect=AssertionError):
        _assert_same_model(build(c), flat)


@pytest.mark.parametrize("q", [2, 3, 5, 65537, 2147483629])
@pytest.mark.parametrize("repeat", [False, True])
def test_numeric_text_needs_only_one_read(q, repeat):
    if not _backend.native_available():
        pytest.skip("needs the native text reader")
    text = "R 0\nX_ERROR(0.125) 0\nM 0\nDETECTOR rec[-1]\n"
    if repeat:
        text = "REPEAT 11 {\n" + text + "}\n"
    text += "OBSERVABLE_INCLUDE(0) rec[-1]\n"
    c = from_stim(text, dimension=q)
    store = operations_of(c)
    unread = store.unread
    assert unread is not None
    build = DetectorErrorModel.from_circuit
    with patch.object(dem, "_SHARE_COMPILES", False):
        flat = build(from_stim(text, dimension=q))
    for _ in range(3):
        actual = build(c)
        _same_mechanisms(actual, flat)
        _assert_same_model(actual, flat)
        assert store.unread is unread


def test_no_walk_on_flat_store():
    c = _unit()
    with patch.object(dem, "_repeated_model", side_effect=AssertionError):
        for _ in range(3):
            assert len(DetectorErrorModel.from_circuit(c).mechanisms) == 1


def test_repeated_model_row_limit():
    if not _backend.native_available():
        pytest.skip("needs the native loop store")
    c = Circuit(1, 2)
    c.add_gate("I", 0)
    with pytest.raises(OverflowError):
        DetectorErrorModel.from_circuit(c * 2 ** 31)


def _unit():
    c = Circuit(1, 2)
    c.add_gate("RESET", 0)
    c.add_gate("N1", 0, noise_channel="f", prob=0.125)
    c.add_gate("M", 0)
    c.add_gate("DETECTOR", expr="rec[-1]")
    return c


@pytest.mark.parametrize("bad_gate", [False, True])
def test_repeated_model_does_not_compare_parameter_types(bad_gate):
    class Meta(type):
        __hash__ = type.__hash__

        def __eq__(self, other):
            if armed and other is dict:
                raise AssertionError("comparing a parameter's class called user code")
            return self is other

    class Expression(str, metaclass=Meta):
        pass

    armed = False
    c = Circuit(1, 2)
    if bad_gate:
        c.add_gate("T", 0)
    c.add_gate("RESET", 0)
    c.add_gate("N1", 0, noise_channel="f", prob=0.125)
    c.add_gate("M", 0)
    c.add_gate("DETECTOR", expr=Expression("rec[-1]"))
    c = c * 31
    armed = True
    if bad_gate:
        with pytest.raises(ValueError, match="does not support T"):
            dem.DetectorErrorModel.from_circuit(c)
    else:
        assert len(dem.DetectorErrorModel.from_circuit(c).mechanisms) == 31


@pytest.mark.parametrize("cyclic", [True, False])
def test_repeated_model_cache_releases_columns_with_owner(cyclic):
    if not _backend.native_available():
        pytest.skip("needs the native loop store")
    c = _unit() * 31
    if cyclic:
        c._cycle = c
    build = dem.DetectorErrorModel.from_circuit
    build(c)
    a, b = build(c), build(c)
    c_ref = weakref.ref(c)
    probability = weakref.ref(a.__dict__["mechanisms"].probability)
    assert probability() is b.__dict__["mechanisms"].probability
    del c, a
    gc.collect()
    assert c_ref() is None
    assert probability() is not None
    assert len(b.mechanisms) == 31
    assert probability() is None


@pytest.mark.parametrize("q", (2, 3, 5))
@pytest.mark.parametrize("merge", (False, True))
@pytest.mark.parametrize("before_repeat", (False, True))
def test_repeated_model_reads_edited_parameters(q, merge, before_repeat):
    if not _backend.native_available():
        pytest.skip("needs the native loop store")
    head, body = Circuit(1, q), Circuit(1, q)
    head.add_gate("M", 0)
    body.add_gate("N1", 0, noise_channel="f", prob=0.012)
    body.add_gate("M", 0)
    body.add_gate("DETECTOR", expr="rec[-1] - rec[-2]")
    if before_repeat:
        params = operations_of(body)[0].params
    c = head + body * 43
    if not before_repeat:
        # This read writes the loop out, while keeping the earlier rows in store.short.
        params = operations_of(c)[1 + 3 * 7].params

    def probabilities():
        model = DetectorErrorModel.from_circuit(c, merge=merge)
        return [m.probability.hex() for m in model.mechanisms]

    old = [(0.012 / (1 - 1 / q)).hex()] * 43
    for _ in range(3):
        assert probabilities() == old
    params["prob"] = 0.041
    expected = old.copy()
    if before_repeat:
        expected = [(0.041 / (1 - 1 / q)).hex()] * 43
    else:
        expected[7] = (0.041 / (1 - 1 / q)).hex()
    assert probabilities() == expected
    params["prob"] = 1.0
    with pytest.raises(ValueError, match="fully mixing"):
        probabilities()
    params["prob"] = 0.012
    assert probabilities() == old
