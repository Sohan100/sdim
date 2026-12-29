"""A nested build must not change the modulus of a native model being read."""
import numpy as np
import pytest

from sdim import _backend, _poisson_build as build
from sdim.dem import DetectorErrorModel, ErrorMechanism, PauliTable

pytestmark = pytest.mark.skipif(_backend._native() is None, reason="requires the native planner")


def _plain(q):
    return DetectorErrorModel(q, 2, 0, [ErrorMechanism(0.125, [{0: 1}, {1: 1}])])


def _tabled(cls):
    table = cls(2, [(1, 0), (0, 1)], [0.25, 0.75])
    return DetectorErrorModel(5, 2, 0, [ErrorMechanism(1.0, [{0: 1}, {1: 1}], table=table)])


def _compare(actual, expected):
    assert actual is not None and expected is not None
    for a, b in zip(actual, expected, strict=True):
        np.testing.assert_array_equal(a, b)


def test_nested_public_pauli_table():
    # Hashing the table during plan construction runs another *public* compile.
    # Both plans use only coefficients 0 and 1. The nested field is larger,
    # so either scaling table has room for every coefficient in this example.
    inner = _plain(7)
    calls = []

    class Nested(PauliTable):
        def __hash__(self):
            calls.append(inner.compile_sampler(seed=42, dtype="auto"))
            return super().__hash__()

    expected = _tabled(PauliTable).sample(256, seed=11, dtype="auto")
    got = _tabled(Nested).sample(256, seed=11, dtype="auto")
    assert calls
    _compare(got, expected)
    assert np.all(got[0].sum(axis=1) == 1)


@pytest.mark.parametrize("columns", [False, True])
def test_nested_table_callback(columns):
    def plan(cls):
        mechanisms = _tabled(cls).mechanisms
        if columns:
            a = lambda *xs: np.array(xs, dtype=np.int64)
            mechanisms = (np.array([1.0]), a(0, 2), a(0, 1, 2), a(0, 1), a(1, 1), a(0), [mechanisms[0].table])
        return build._native_plan(mechanisms, 5, 2, 256)

    expected = plan(PauliTable)

    class Nested(PauliTable):
        def __hash__(self):
            assert build._native_plan(_plain(7).mechanisms, 7, 2, 256) is not None
            return super().__hash__()

    _compare(plan(Nested), expected)


def test_nested_read_during_field_access():
    # No table or table callback. A nested read from attribute access must
    # also leave the enclosing plan's field and shape cache intact.
    plain = _plain(5).mechanisms
    expected = build._native_plan(plain, 5, 2, 256)
    native = _backend._native()
    tables = build._Tables(5)
    access = []

    class Row:
        table = None
        generators = [{0: 1}, {1: 1}]

        @property
        def probability(self):
            access.append(build._native_plan(_plain(7).mechanisms, 7, 2, 256))
            return 0.125

    made = native.poisson_plan([Row()], Row, 5, 2, 256, *build._plan_rules(5, 256),
                               build._rate_words, build._slow_counts, tables.index, tables.parts, True)
    assert len(access) == 1 and access[0] is not None
    assert made is not None and expected is not None
    np.testing.assert_array_equal(made[5], expected.entry)


def test_interrupted_nested_read():
    expected = build._native_plan(_plain(5).mechanisms, 5, 2, 256)

    class Interrupted(PauliTable):
        def __hash__(self):
            assert build._native_plan(_plain(7).mechanisms, 7, 2, 256) is not None
            raise RuntimeError("cancelled table")

    with pytest.raises(RuntimeError, match="cancelled table"):
        build._native_plan(_tabled(Interrupted).mechanisms, 5, 2, 256)
    _compare(build._native_plan(_plain(5).mechanisms, 5, 2, 256), expected)
