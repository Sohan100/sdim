"""
The law of noise events (sdim/_poisson_rates.py, docs/design/noise-events.md).

Every circuit below has two Bell pairs whose four detectors read the X and Z part of a Pauli on each of two
qudits, so its law shows a channel completely. The law of the events is worked out here from the
rates alone and compared with the exact laws of tests/_law.py, which know nothing about events.
"""

import itertools
import math
from fractions import Fraction

import mpmath
import numpy as np
import pytest

from . import _law
from sdim import Circuit, _backend, _poisson_build
from sdim import _poisson_rates as rates
from sdim.dem import DetectorErrorModel, ErrorMechanism, PauliTable, _class_split
from sdim.pauli_channel import STAR

UNIT = 2.0 ** -rates.RATE_BITS


def _circuit(q, *noise):
    """Two Bell pairs on (0, 1) and (2, 3), noise on 0 and 2, and a detector for each exponent."""
    circuit = Circuit(4, q)
    circuit.add_gate("RESET", [0, 1, 2, 3])
    for a in (0, 2):
        circuit.add_gate("H", a)
        circuit.add_gate("CNOT", a, a + 1)
    for name, qudits, params in noise:
        circuit.add_gate(name, *qudits, **params)
    for a in (0, 2):
        circuit.add_gate("CNOT_INV", a, a + 1)
        circuit.add_gate("H_INV", a)
    circuit.add_gate("M", [0, 1, 2, 3])
    for k in range(4):
        circuit.add_gate("DETECTOR", expr=f"rec[{k - 4}]")
    return circuit


def _noises(q):
    n1, n2 = (0,), (0, 2)
    both = {(a, b): 0.001 * (1 + a) + 0.002 * b for a, b in itertools.product(range(q), repeat=2) if a or b}
    distribution = [0.0] * q ** 4
    distribution[1], distribution[q + 1], distribution[q ** 3] = 0.01, 0.002, 0.03
    distribution[0] = 1.0 - sum(distribution)
    out = {
        "depolarizing one": [("N1", n1, dict(noise_channel="d", prob=0.05))],
        "flip": [("N1", n1, dict(noise_channel="f", prob=0.1))],
        "phase": [("N1", n1, dict(noise_channel="p", prob=0.2))],
        "flip near full mixing": [("N1", n1, dict(noise_channel="f", prob=(q - 1) / q - 1e-9))],
        "depolarizing two": [("N2", n2, dict(prob=0.03))],
        "classes": [("N1", n1, dict(pauli_probs={"X*": 0.01, "Z*": 0.02, "X*Z*": 0.003}))],
        "classes two": [("N2", n2, dict(pauli_probs={"Z*,I": 0.02, "I,Z*": 0.03, "Z*,Z*": 0.01}))],
        "one Pauli": [("N1", n1, dict(pauli_probs={"X": 0.1}))],
        "two Paulis": [("N1", n1, dict(pauli_probs={"X": 0.01, "Z": 0.1}))],
        "every Pauli": [("N1", n1, dict(pauli_probs=both))],
        "two-qudit table": [("N2", n2, dict(pauli_probs={"X,Z": 0.3, "I,X": 0.05}))],
        "prob_dist": [("N2", n2, dict(prob_dist=distribution))],
        "full table": [("N1", n1, dict(pauli_probs={"X": 0.25, "Z": 0.75}))],
        "several": [("N1", n1, dict(noise_channel="d", prob=0.05)), ("N1", n1, dict(noise_channel="f", prob=0.1)),
                    ("N1", (2,), dict(pauli_probs={"X": 0.1, "XZ": 0.02})), ("N2", n2, dict(prob=0.03)),
                    ("N1", (2,), dict(noise_channel="p", prob=0.01)), ("N1", n1, dict(noise_channel="f", prob=0.02))],
    }
    return out


def _model(q, noise):
    circuit = _circuit(q, *noise)
    return circuit, DetectorErrorModel.from_circuit(circuit)


def _elements(source, q, n):
    """What one event adds, as {shift: probability}."""
    def vector(row, factor=1):
        shift = [0] * n
        for target, value in row:
            shift[target] = factor * value % q
        return tuple(shift)

    if source.kind == rates.FIXED:
        return {vector(source.rows[0]): Fraction(1)}
    if source.kind == rates.LINE:
        return {vector(source.rows[0], a): Fraction(1, q - 1) for a in range(1, q)}
    if source.kind == rates.ONCE:
        rows = [vector(row) for row in source.rows]
        return {tuple(sum(a * v for a, v in zip(choice, column)) % q for column in zip(*rows)):
                Fraction(w, sum(source.weights)) for choice, w in zip(source.choices, source.weights)}
    out = {}
    for factors in itertools.product(range(q), repeat=len(source.rows)):
        shift = tuple(sum(v) % q for v in zip(*(vector(row, a) for row, a in zip(source.rows, factors))))
        out[shift] = out.get(shift, 0) + Fraction(1, q ** len(source.rows))
    return out


def _shifted_sum(law, elements):
    return sum(float(p) * np.roll(law, shift, axis=tuple(range(law.ndim))) for shift, p in elements.items())


def _event_law(sources, q, n):
    """The law of the events: for every source the sum over its number of events, term by term."""
    law = np.zeros((q,) * n)
    law[(0,) * n] = 1.0
    for source in sources:
        elements = _elements(source, q, n)
        if source.rate is None:
            law = _shifted_sum(law, elements)
            continue
        mean = source.rate * UNIT
        if source.kind == rates.ONCE:
            law = math.exp(-mean) * law - math.expm1(-mean) * _shifted_sum(law, elements)
            continue
        weight, term, total, k = math.exp(-mean), law, 0.0, 0
        while k < 10 + 12 * mean or weight > 1e-20:
            total = total + weight * term
            k += 1
            weight *= mean / k
            term = _shifted_sum(term, elements)
        law = total
    return law


NOISES = list(_noises(2))


@pytest.mark.parametrize("q", [2, 3, 5])
@pytest.mark.parametrize("name", NOISES)
def test_events_have_the_law_of_the_channel(q, name):
    circuit, dem = _model(q, _noises(q)[name])
    law = _event_law(rates.event_sources(dem), q, 4)
    # The first law reads the circuit and the second one the model.
    assert np.abs(law - _law.circuit_law(circuit)).max() < 1e-12
    assert np.abs(law - _law.dem_law(dem)).max() < 1e-12


@pytest.mark.parametrize("q", [2, 3, 5])
@pytest.mark.parametrize("name", NOISES)
def test_rates_are_exact_to_35_digits(q, name):
    """Every character of the event law, from the integer rates, against the exact one of the model."""
    _, dem = _model(q, _noises(q)[name])
    sources = [(s, _elements(s, q, 4)) for s in rates.event_sources(dem)]
    channels = []
    for m in dem.mechanisms:
        rows = [tuple(g.get(t, 0) for t in range(4)) for g in m.generators]
        if m.table is None:
            choices = [(Fraction(m.probability) / q ** len(rows), a) for a in itertools.product(range(q), repeat=len(rows))]
        else:
            choices = list(zip(map(Fraction, m.table.probabilities.tolist()), m.table.coefficients.tolist()))
        shifts = {}
        for p, a in choices:
            shift = tuple(sum(x * r[t] for x, r in zip(a, rows)) % q for t in range(4))
            shifts[shift] = shifts.get(shift, 0) + p
        channels.append(shifts)
    with mpmath.workdps(50):
        roots = [mpmath.expjpi(mpmath.mpf(2 * k) / q) if q > 2 else mpmath.mpf((-1) ** k) for k in range(q)]

        def transform(elements, c):
            by_phase = [Fraction(0)] * q
            for shift, p in elements.items():
                by_phase[sum(x * y for x, y in zip(shift, c)) % q] += p
            return mpmath.fsum(mpmath.mpf(p.numerator) / p.denominator * r for p, r in zip(by_phase, roots))

        for c in itertools.islice(itertools.product(range(q), repeat=4), 0, None, 1 if q < 5 else 13):
            exact = mpmath.mpf(1)
            for shifts in channels:
                p = sum(shifts.values())
                exact *= 1 - mpmath.mpf(p.numerator) / p.denominator + transform(shifts, c)
            events = mpmath.mpf(1)
            for source, elements in sources:
                f = transform(elements, c)
                if source.rate is None:
                    events *= f
                elif source.kind == rates.ONCE:
                    keep = mpmath.exp(-mpmath.ldexp(source.rate, -rates.RATE_BITS))
                    events *= keep + (1 - keep) * f
                else:
                    events *= mpmath.exp(-mpmath.ldexp(source.rate, -rates.RATE_BITS) * (1 - f))
            assert abs(exact - events) < mpmath.mpf(10) ** -35


@pytest.mark.parametrize("q", [2, 3, 5])
def test_events_of_a_tile_are_independent_between_shots(q):
    """
    A Poisson number of events for three shots together, each thrown on a uniform shot, gives three
    independent shots with the right law.
    """
    sources = [rates.Source(rates.LINE, 0, (((0, 1),),)), rates.Source(rates.SPAN, 0, (((0, 1),),))]
    means, shots = [0.3, 0.2], 3
    event = {}
    for source, mean in zip(sources, means):
        for shift, p in _elements(source, q, 1).items():
            for shot in range(shots):
                where = tuple(shift[0] if s == shot else 0 for s in range(shots))
                event[where] = event.get(where, 0.0) + float(p) * mean / sum(means) / shots
    total = shots * sum(means)
    term = np.zeros((q,) * shots)
    term[(0,) * shots] = 1.0
    joint, weight = 0.0, math.exp(-total)
    for k in range(1, 60):
        joint = joint + weight * term
        weight *= total / k
        term = _shifted_sum(term, event)
    one = _event_law([s._replace(rate=int(m / UNIT)) for s, m in zip(sources, means)], q, 1)
    assert np.abs(joint - np.einsum("a,b,c->abc", one, one, one)).max() < 1e-13


def test_closed_forms():
    with mpmath.workdps(60):
        for q, m, p in itertools.product([2, 3, 5, 7, 65537, 2147483629], [1, 2, 4], [1e-300, 1e-9, 0.001, 0.3]):
            size = q ** m
            pi = p / (1.0 - 1 / size)
            expected = mpmath.floor(-mpmath.log1p(-mpmath.mpf(pi)) * 2 ** rates.RATE_BITS)
            assert rates.subgroup_rate(pi) == expected
        top = 1.0 - 2.0 ** -53
        assert rates.subgroup_rate(top) == mpmath.floor(53 * mpmath.log(2) * 2 ** rates.RATE_BITS)
    assert rates.subgroup_rate(0.0) == 0
    assert rates.subgroup_rate(1.0) is None
    for bad in (-1e-9, 1.0000001, math.nan):
        with pytest.raises(ValueError):
            rates.subgroup_rate(bad)


def test_the_slow_logarithm_agrees():
    rng = np.random.default_rng(1)
    for p in rng.random(200).tolist() + [1e-18, 1e-40, 0.5]:
        n, d = p.as_integer_ratio()
        assert rates._neg_log_slow(d - n, d) == rates.neg_log_ratio(d - n, d)


def _some_probabilities():
    rng = np.random.default_rng(2)
    yield from (0.0, 5e-324, 2.0 ** -1022, 1e-15, 2.0 ** -129, 2.0 ** -128, 2.0 ** -127, 0.5, 0.75, 1.0 - 2.0 ** -53)
    for e in range(1, 200):     # the edges of the binades, where the series and its length change
        yield from (2.0 ** -e, math.nextafter(2.0 ** -e, 0.0), math.nextafter(2.0 ** -e, 1.0))
    for r in range(64, 129):    # 1 - p = 64 / r and its neighbours, where the table of logarithms changes
        for x in (64 / r, 32 / r):
            yield from (1.0 - x, 1.0 - math.nextafter(x, 0.0), abs(1.0 - math.nextafter(x, 1.0)))
    for j in range(1, 129):     # small p, where the other table changes
        c = j / 2 ** 14
        yield from (c, math.nextafter(c, 0.0), math.nextafter(c, 1.0))
    yield from rng.random(2000).tolist()
    yield from (1.0 - 2.0 ** -rng.uniform(0, 53, 1000)).tolist()
    yield from (2.0 ** -rng.uniform(0, 200, 4000)).tolist()


def test_the_native_rates_are_the_python_rates():
    native = _backend._native()
    if native is None:
        pytest.skip("needs sdim._native")
    values = list(_some_probabilities())
    limbs, settled = native.poisson_rates(np.array(values))
    assert settled.mean() > 0.99
    for p, words, sure in zip(values, limbs.tolist(), settled.tolist()):
        assert not sure or tuple(words) == _poisson_build._limbs(rates.subgroup_rate(p)), p
    assert not native.poisson_rates(np.array([1.0, -1e-9, 1.5, math.inf, math.nan]))[1].any()


@pytest.mark.parametrize("q", [2, 3, 5, 7, 65537, 2147483629])
def test_the_native_plan_has_the_python_rates(q):
    if _backend._native() is None:
        pytest.skip("needs sdim._native")
    rng = np.random.default_rng(q)
    for p in (2.0 ** -rng.uniform(0, 130, 200)).tolist() + [5e-324, 1.0 - 2.0 ** -53]:
        for generators in ([{0: 1}], [{0: 1}, {1: 1}]):
            dem = DetectorErrorModel(q, 2, 0, [ErrorMechanism(p, generators)])
            made = _poisson_build._native_plan(dem.mechanisms, q, 2, 1024)
            rate = rates.subgroup_rate(p)
            rate = rate * (q - 1) // q if len(generators) == 1 else rate
            assert [tuple(m) for m in made.mean.tolist()] == ([_poisson_build._limbs(rate)] if rate else [])


@pytest.mark.parametrize("doubt", [2 ** 63, 2 ** 64 - 1])
def test_python_decides_the_rates_that_the_native_code_does_not_settle(monkeypatch, doubt):
    """No probability with an unsettled floor is known, so the test makes the native code doubt more than it has to."""
    native = _backend._native()
    if native is None:
        pytest.skip("needs sdim._native")
    asked = []

    def slow(p, *q):
        asked.append(p)
        return slow_rate(p, *q)

    values = (10.0 ** -np.random.default_rng(3).uniform(0, 15, 300)).tolist()
    expected = [rates.subgroup_rate(p) for p in values]
    settled = native.poisson_rates(np.array(values), doubt)[1]
    assert (settled == 0).all() if doubt == 2 ** 64 - 1 else 75 < settled.sum() < 225

    class Doubting:
        poisson_rates = staticmethod(lambda p: native.poisson_rates(p, doubt))
        poisson_plan = staticmethod(lambda *args: native.poisson_plan(*args, doubt))

    dem = DetectorErrorModel(2, 3, 0, [ErrorMechanism(p, [{0: 1}, {1: 1}]) for p in values])
    plan = _poisson_build._native_plan(dem.mechanisms, 2, 3, 1024)
    monkeypatch.setattr(_backend, "_native", lambda: Doubting)
    slow_rate = rates.subgroup_rate
    monkeypatch.setattr(rates, "subgroup_rate", slow)
    assert rates.subgroup_rates(values) == expected
    assert len(asked) == (settled == 0).sum()
    asked.clear()
    slow_rate = _poisson_build._rate_words
    monkeypatch.setattr(_poisson_build, "_rate_words", slow)
    doubted = _poisson_build._native_plan(dem.mechanisms, 2, 3, 1024)
    assert len(asked) == (settled == 0).sum()
    for a, b in zip(plan, doubted):
        assert np.array_equal(a, b)


def test_the_close_rates_are_below_the_exact_ones():
    native = _backend._native()
    if native is None:
        pytest.skip("needs sdim._native")
    rng = np.random.default_rng(8)
    p = np.concatenate((2.0 ** -rng.uniform(7, 30, 20000), np.arange(1, 1 << 14) / 2.0 ** 21,
                        2.0 ** -np.arange(8, 31), 2.0 ** -np.arange(7, 30) * (1 - 2.0 ** -53)))
    close, taken = native.poisson_close_rates(p)
    exact, settled = native.poisson_rates(p)
    assert taken.all() and settled.all() and not close[:, 2].any()
    less = [int(a[1] - b[1]) * 2 ** 64 + int(a[0]) - int(b[0]) for a, b in zip(exact.astype(object), close.astype(object))]
    assert 0 <= min(less) and max(less) < 3 * 2 ** 31 + 8     # the bound of the code, of the 2**34 that the builder allows
    outside = np.array([0.0, 2.0 ** -7, 2.0 ** -30 * (1 - 2.0 ** -53), 0.5, 1.0, -0.001, math.nan, math.inf])
    assert not native.poisson_close_rates(outside)[1].any()


def _sums():
    """Integers x below 2**128 for the rates -ln(1 - x / 2**128)."""
    rng = np.random.default_rng(12)
    words = [int.from_bytes(rng.bytes(16), "little") for _ in range(30000)]
    values = [w >> int(k) for w, k in zip(words, rng.integers(0, 128, len(words)))]
    values += words[:5000]
    values += [sum(int(p * 2.0 ** 128) for p in 10 ** rng.uniform(-6, -1.5, 8)) for _ in range(5000)]
    values += [(1 << k) + d for k in range(128) for d in (-1, 0, 1, 5)]
    return values + [(1 << 128) - (1 << k) - d for k in range(3, 128) for d in (0, 1)]


def test_the_native_rates_of_sums():
    if _backend._native() is None:
        pytest.skip("needs sdim._native")
    values = _sums()
    words = np.frombuffer(b"".join(x.to_bytes(16, "little") for x in values), dtype="<u8").reshape(-1, 2)
    limbs, settled = _backend._native().poisson_sum_rates(words.astype(np.uint64))
    # The rest is close to 1, or its logarithm is close to a whole number of units.
    assert settled.mean() > 0.98
    for x, (low, middle, high), known in zip(values, limbs.tolist(), settled.tolist()):
        assert (low | middle << 64 | high << 128) == (rates.neg_log_ratio((1 << 128) - x, 1 << 128) if known else 0)
    # A larger possible error leaves more to Python and changes nothing else.
    fewer, sure = _backend._native().poisson_sum_rates(words.astype(np.uint64), 2 ** 63)
    assert 0.5 < sure.mean() < 0.8      # the logarithm of a small sum has only zeros after its floor
    assert np.array_equal(fewer[sure != 0], limbs[sure != 0]) and not (sure & ~settled & 1).any()


@pytest.mark.parametrize("bits", [1, 53, 128, 129, 1074])
def test_the_rates_of_sums(bits):
    one = 1 << bits
    values = sorted({0, 1, one // 3, one // 2, one - 1, *(x % one for x in _sums()[:50])})
    expected = [rates.neg_log_ratio(one - x, one) for x in values]
    assert rates.sum_rates(values, bits) == expected
    with _backend._without_native():
        assert rates.sum_rates(values, bits) == expected
    assert rates.sum_rates([], bits) == []


@pytest.mark.parametrize("q", [2, 3, 7, 65537, 2147483629])
def test_the_parts_of_a_table_are_those_of_the_fractions(q):
    rng = np.random.default_rng(q)
    kinds = set()
    for k in range(400):
        n, rank = 2 * int(rng.integers(1, 3)), int(rng.integers(1, 5))
        # Every pair of a row and a column, some of them twice, and responses that are zero or equal.
        coefficients = rng.integers(-3 if k % 2 else 0, min(q, 2 ** 31), (int(rng.integers(1, 12)), n))
        kind = k % 5
        p = rng.random(len(coefficients)) * 10.0 ** rng.uniform(-5, 0) / len(coefficients)
        if kind == 1:
            p[:] = 0.0
            p[0] = 1.0
        elif kind == 2:
            p = 2.0 ** -np.arange(1, len(p) + 1)
            p[-1] *= 2 if k % 2 else 1
        elif kind == 3:
            p[0] = 1e-300
        elif kind == 4:
            p[rng.random(len(p)) < 0.4] = 0.0
        coefficients = np.unique(coefficients % q, axis=0)
        table = PauliTable(n, coefficients, p[:len(coefficients)])
        coordinates = [tuple(int(x) for x in rng.integers(0, min(q, 3) if k % 3 else q, rank)) for _ in range(n)]
        choices = rates.table_choices(table, coordinates, q)
        expected = rates.table_rates(choices, q)
        if expected is not None:
            expected = expected, None, (), ()
        elif choices:
            rate, weights = rates.once_rate(choices)
            expected = None, rate, tuple(choices), weights
        else:
            expected = [], None, (), ()
        kinds.add((expected[0] is None, expected[1] is None, bool(expected[2])))
        assert rates.table_parts(table, coordinates, q) == expected
        with _backend._without_native():
            assert rates.table_parts(table, coordinates, q) == expected
    # Rates or nothing, first events with a rate, and first events in every shot.
    assert len(kinds) == 3


def test_a_table_above_one_has_no_parts():
    table = PauliTable(2, [[1, 0], [0, 1]], [0.5, 0.5])
    object.__setattr__(table, "probabilities", np.array([0.5, 0.75]))
    for q in (2, 3):
        with pytest.raises(ValueError, match="sum to more than 1"):
            rates.table_parts(table, [(1, 0), (0, 1)], q)


@pytest.mark.parametrize("q", [2, 3, 65537])
@pytest.mark.parametrize("doubt", [2 ** 45, 2 ** 53, 2 ** 58, 2 ** 61, 2 ** 62])
def test_a_wider_margin_of_the_close_rates_changes_no_plan(monkeypatch, q, doubt):
    native = _backend._native()
    if native is None:
        pytest.skip("needs sdim._native")
    rng = np.random.default_rng(q)
    p = np.concatenate((2.0 ** -rng.uniform(1, 32, 600), 2.0 ** -np.arange(8, 30), [1e-3, 1e-3, np.nextafter(1e-3, 1)]))
    dem = DetectorErrorModel(q, 9, 0, [
        ErrorMechanism(x, [{int(t): 1} for t in rng.choice(9, rng.integers(1, 3), replace=False)]) for x in p.tolist()])
    plan = _poisson_build._native_plan(dem.mechanisms, q, 9, 1024)
    with _backend._without_native():
        slow = _poisson_build.build_plan(dem)

    class Doubting:
        poisson_plan = staticmethod(lambda *args: native.poisson_plan(*args, doubt))

    monkeypatch.setattr(_backend, "_native", lambda: Doubting)
    for a, b, c in zip(plan, _poisson_build._native_plan(dem.mechanisms, q, 9, 1024), slow):
        assert np.array_equal(a, b) and np.array_equal(a, c)


def test_the_rates_of_a_list():
    values = list(_some_probabilities())[:900] + [0.25, 1.0, 0.25]
    expected = [rates.subgroup_rate(p) for p in values]
    assert rates.subgroup_rates(values) == expected
    with _backend._without_native():
        assert rates.subgroup_rates(np.array(values)) == expected
    assert rates.subgroup_rates([]) == []
    for bad in (-1e-9, 1.0000001, math.nan):
        with pytest.raises(ValueError):
            rates.subgroup_rates([0.1, bad])


def test_class_keys_give_the_rates_of_the_split():
    """At any q a class channel has the rates of its subgroups, with no loop over residues."""
    star = {(STAR, 0): 0.01, (0, STAR): 0.02, (STAR, STAR): 0.003}
    for q in (3, 5, 65537, 2147483629):
        circuit = _circuit(q, ("N1", (0,), dict(pauli_probs={"X*": 0.01, "Z*": 0.02, "X*Z*": 0.003})))
        sources = rates.event_sources(DetectorErrorModel.from_circuit(circuit))
        expected = sorted(rates.subgroup_rate(pi) for _, pi in _class_split(star, q, 1, "N1"))
        got = sorted(s.rate if s.kind == rates.SPAN else -(-s.rate * q // (q - 1)) for s in sources)
        assert len(got) == 3 and all(abs(a - b) <= 2 for a, b in zip(got, expected))


# --------------------------------------------------------------------------
# Channels without a rate

def _channel_rates(probabilities, q):
    """
    The rates of a channel on Z_q^k from the principal logarithms of its Fourier transform, in floating point:
    the general formula of the note.
    """
    values = np.fft.fftn(probabilities)
    return np.fft.ifftn(np.log(values)).real


@pytest.mark.parametrize("q", [3, 5, 7])
def test_a_single_pauli_has_a_negative_rate_above_two(q):
    channel = np.zeros(q)
    channel[0], channel[1] = 0.9, 0.1
    assert _channel_rates(channel, q)[2] < -0.005


def test_a_single_pauli_has_a_rate_at_two():
    found = rates.qubit_channel_rates([Fraction(9, 10), Fraction(1, 10)])
    assert found[1] * UNIT == pytest.approx(-0.5 * math.log1p(-0.2), rel=1e-15)
    assert rates.qubit_channel_rates([Fraction(1, 2), Fraction(1, 2)]) is None
    assert rates.qubit_channel_rates([Fraction(1, 10), Fraction(9, 10)]) is None


def test_independent_flips_written_as_a_table_have_no_joint_rate():
    x, z = Fraction(1, 8), Fraction(1, 16)
    table = [(1 - x) * (1 - z), x * (1 - z), (1 - x) * z, x * z]
    found = rates.qubit_channel_rates(table)
    assert found[3] == 0 and found[1] > found[2] > 0
    table[3] -= Fraction(1, 2 ** 60)
    table[0] += Fraction(1, 2 ** 60)
    assert rates.qubit_channel_rates(table) is None


@pytest.mark.parametrize("q", [2, 5])
def test_every_mechanism_has_its_own_source(q):
    dem = DetectorErrorModel(q, 2, 0, [
        ErrorMechanism(0.1, [{0: 1, 1: 2}]), ErrorMechanism(0.2, [{0: 3, 1: 1}]),
        ErrorMechanism(0.1, [{0: 1}, {1: 1}]), ErrorMechanism(0.1, [{0: 1, 1: 1}, {1: 4}]),
        ErrorMechanism(0.1, [{0: 1}, {0: 3}]), ErrorMechanism(0.3, [{}]), ErrorMechanism(0.0, [{1: 1}]),
        ErrorMechanism(1.0, [{1: 1}]), ErrorMechanism(1.0, [{1: 1}])])
    sources = rates.event_sources(dem)
    one = rates.FIXED if q == 2 else rates.LINE
    # {1: 4} is empty at q = 2.
    fourth = one if q == 2 else rates.SPAN
    assert [s.kind for s in sources] == [one, one, rates.SPAN, fourth, one, rates.SPAN, rates.SPAN]
    assert [s.rate is None for s in sources] == [False] * 5 + [True] * 2
    assert sources[2].rate == rates.subgroup_rate(0.1)
    assert [s.rate for s in sources[:2]] == [rates.subgroup_rate(p) * (q - 1) // q for p in (0.1, 0.2)]
    law = _event_law(sources, q, 2)
    assert np.abs(law - _law.dem_law(dem)).max() < 1e-13


def test_the_rows_at_two_are_the_first_independent_generators():
    a, b, c = {0: 1, 5: 1}, {3: 1, 5: 1}, {1: 1}
    both = {0: 1, 3: 1}
    dem = DetectorErrorModel(2, 6, 0, [ErrorMechanism(0.1, [b, a, both, c]), ErrorMechanism(0.1, [both, both, a, b]),
                                       ErrorMechanism(0.1, [{2: 2}, c, c])])
    frozen = [tuple(tuple(sorted(row.items())) for row in rows) for rows in ([b, a, c], [both, a], [c])]
    assert [s.rows for s in rates.event_sources(dem)] == frozen


@pytest.mark.parametrize("q", [2, 3])
def test_only_spans_and_first_events_happen_in_every_shot(q):
    """pi = 1 is uniform with the zero element, so it is no FIXED row and no LINE, whatever its rank."""
    full = PauliTable(2, [(1, 0), (0, 1)], [0.25, 0.75])
    for m in ([{0: 1}], [{0: 1}, {1: 1}], [{0: 1}, {1: 1}, {0: 1, 1: 1}]):
        dem = DetectorErrorModel(q, 2, 0, [ErrorMechanism(1.0, m)])
        source, = rates.event_sources(dem)
        assert source.kind == rates.SPAN and source.rate is None and len(source.rows) == min(len(m), 2)
        assert np.abs(_event_law([source], q, 2) - _law.dem_law(dem)).max() < 1e-15
    source, = rates.event_sources(DetectorErrorModel(q, 2, 0, [ErrorMechanism(1.0, [{0: 1}, {1: 1}], table=full)]))
    assert source.kind == rates.ONCE and source.rate is None and source.weights == (1, 3)


def test_the_largest_rate_of_a_mechanism():
    top = 1.0 - 2.0 ** -53
    for q, kind in ((2, rates.FIXED), (3, rates.LINE)):
        dem = DetectorErrorModel(q, 1, 0, [ErrorMechanism(top, [{0: 1}]) for _ in range(10)])
        sources = rates.event_sources(dem)
        assert len(sources) == 10 and all(s.kind == kind for s in sources)
        share = rates.subgroup_rate(top) * (q - 1) // q
        assert all(s.rate == share < 37 << rates.RATE_BITS for s in sources)


def test_a_table_above_one_is_refused():
    table = PauliTable(2, [(1, 0), (0, 1)], [0.6, 0.6])
    dem = DetectorErrorModel(3, 2, 0, [ErrorMechanism(1.2, [{0: 1}, {1: 1}], table=table)])
    with pytest.raises(ValueError, match="more than 1"):
        rates.event_sources(dem)


@pytest.mark.parametrize("q", [2, 3, 5, 7, 65537, 2147483629])
def test_the_number_of_sources_does_not_grow_with_q(q):
    noise = [("N1", (0,), dict(noise_channel="d", prob=0.05)), ("N2", (0, 2), dict(prob=0.03)),
             ("N1", (2,), dict(noise_channel="f", prob=0.1)), ("N1", (2,), dict(pauli_probs={"X": 0.1}))]
    sources = rates.event_sources(DetectorErrorModel.from_circuit(_circuit(q, *noise)))
    assert len(sources) == 4


@pytest.mark.parametrize("exponent", [-100, -126, -127, -128, -129, -130, -1000])
def test_rates_around_one_unit_equal_the_slow_ones(exponent):
    """A rate below one unit of 2**-128 is 0, and no logarithm is needed to know it."""
    for mantissa in (1.0, 1 + 2 ** -52, 1.5, 2 - 2 ** -52):
        n, d = (mantissa * 2.0 ** exponent).as_integer_ratio()
        rate = rates.neg_log_ratio(d - n, d)
        assert rate == rates._neg_log_slow(d - n, d) and (rate == 0) == (exponent < -128)
