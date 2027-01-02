"""
Error models of noise channels with rates of their own: the arrays that sdim._native makes of them (sdim._model_store.TableStore)
hold what the Python code makes, for every reader of a model.
"""
import copy
import math
import pickle
import random
import signal
import struct
import subprocess
import sys
import textwrap
import threading
import time

import numpy as np
import pytest

import sdim._backend as backend
from sdim import Circuit
from sdim._model_store import ModelStore, TableStore
from sdim._poisson_build import build_plan
from sdim._poisson_fired import build_fired_plan
from sdim.dem import DetectorErrorModel, ErrorMechanism, PauliTable
from sdim.fault_count import _counted_mechanisms
from sdim.reports import _dem_part

pytestmark = pytest.mark.skipif(backend._native() is None, reason="needs the native extension")

PRIMES = [2, 3, 7, 257, 65537, 2147483647]
COMPOSITE = [4, 6, 2147483646]


def _rates(rng, count, total):
    parts = [rng.choice((rng.random(), 1e-9, rng.random() * 1e-3)) for _ in range(count)]
    return [p / math.fsum(parts) * total for p in parts]


def _table(rng, q, sites):
    """Random explicit Paulis, with rates of 0, sums of 1 and tables of one entry or none."""
    def exponent():
        return rng.choice((0, 0, 1, q - 1, rng.randrange(q)))
    keys = {tuple(exponent() for _ in range(2 * sites)) for _ in range(rng.choice((1, 2, 4, 30)))}
    keys = sorted(keys - {(0,) * (2 * sites)})
    rng.shuffle(keys)
    table = dict(zip(keys, _rates(rng, len(keys), rng.choice((1e-3, .1, .5, .9))))) if keys else {}
    if keys and rng.random() < .2:
        table[keys[0]] = 0.0
    if rng.random() < .1:
        table = {(1,) + (0,) * (2 * sites - 1): 1.0}
    return table


def _circuit(q, seed):
    """A repetition code of three rounds in which the noise is random."""
    rng = random.Random(seed)
    n = rng.randrange(2, 5)
    c = Circuit(2 * n - 1, q)
    shared = _table(rng, q, 2)

    def noise():
        a, b = rng.sample(range(2 * n - 1), 2)
        kind = rng.randrange(8)
        if kind < 3:
            c.add_gate("N1", a, pauli_probs=_table(rng, q, 1))
        elif kind < 5:
            c.add_gate("N2", a, b, pauli_probs=_table(rng, q, 2))
        elif kind == 5:
            c.add_gate("N2", a, b, pauli_probs=shared)
        elif kind == 6:
            c.add_gate("N1", a, noise_channel=rng.choice("dfp"), prob=rng.choice((.01, 0.0)))
        elif q < 5:
            rates = np.array(_rates(rng, q ** 4, 1.0))
            rates[rng.sample(range(q ** 4), q ** 4 // 2)] = 0
            c.add_gate("N2", a, b, prob_dist=rates / rates.sum())
        else:
            c.add_gate("N2", a, b, prob=.01)

    for r in range(3):
        for i in range(n - 1):
            noise()
            c.add_gate("CNOT", i, n + i)
            c.add_gate("CNOT_INV", i + 1, n + i)
            noise()
            c.add_gate("M", n + i)
            k = r * (n - 1) + i
            c.add_gate("DETECTOR", expr=f"rec[{k}] - rec[{k - n + 1}]" if r else f"rec[{k}]")
    for i in range(n):
        c.add_gate("M", i)
    c.add_gate("LOGICAL_OBSERVABLE", expr=f"rec[{3 * (n - 1)}]")
    return c


def _bits(x):
    return struct.pack("<d", x)


def _key(dem):
    """Every field of a model, with the objects of the tables told apart by identity."""
    number = {}
    mechanisms = []
    for m in dem.mechanisms:
        table = m.table
        mechanisms.append((_bits(m.probability), [list(g.items()) for g in m.generators], m.source,
                           None if table is None else (number.setdefault(id(table), len(number)), table.coefficients.tolist(),
                                                       table.probabilities.tobytes())))
    return (dem.dimension, dem.num_detectors, dem.num_observables, list(dem.detector_labels), dem.approximate,
            getattr(dem, "line_mechanism", None), mechanisms)


def _listed(dem):
    """The model with a list of mechanisms in the place of its arrays."""
    dem.mechanisms
    return dem


def _model(c, merge=True):
    return DetectorErrorModel.from_circuit(c, merge=merge, check_dimension_prime=False)


def _without(work):
    with backend._without_native():
        return work()


def _result(work):
    try:
        return work()
    except Exception as error:
        return type(error), str(error)


@pytest.mark.parametrize("q", PRIMES + COMPOSITE)
def test_models_are_those_of_the_python_code(q):
    stores = 0
    for seed in range(30):
        for merge in (True, False):
            dem = _model(_circuit(q, seed), merge)
            stores += type(dem.__dict__["mechanisms"]) is TableStore
            plain = _without(lambda: _model(_circuit(q, seed), merge))
            assert type(plain.__dict__["mechanisms"]) is list
            assert _dem_part(dem) == _dem_part(plain)
            for mine, other in zip(_counted_mechanisms(dem), _counted_mechanisms(plain)):
                assert np.array_equal(mine, other)
            for mine, other in zip(dem._table_arrays() or (), plain._table_arrays() or (), strict=True):
                assert np.array_equal(mine, other)
            assert str(dem) == str(plain)
            assert _key(dem) == _key(plain)
            merged, other = _model(_circuit(q, seed), False), _without(lambda: _model(_circuit(q, seed), False))
            merged.merge_lines()
            _without(other.merge_lines)
            assert _key(merged) == _key(other)
    assert stores > 50


@pytest.mark.parametrize("q", PRIMES)
def test_lines_are_those_of_the_python_code(q):
    for seed in range(30):
        for make in (lambda: _model(_circuit(q, seed)), lambda: _listed(_model(_circuit(q, seed), False))):
            works = [lambda d: _key(d.to_generator_lines(approximate=True)), lambda d: _key(d.to_generator_lines()),
                     lambda d: _key(d.to_lines())]
            if q < 300:
                works += [lambda d: _key(d.to_lines(approximate=True)), lambda d: _key(d.to_lines(3, approximate=True)),
                          lambda d: [a.tobytes() for a in d._line_arrays(True)]]
            for work in works:
                assert _result(lambda: work(make())) == _result(lambda: _without(lambda: work(make())))


@pytest.mark.parametrize("q", [2, 3, 6])
def test_samples_are_those_of_the_list(q):
    for seed in range(10):
        dem, listed = _model(_circuit(q, seed)), _listed(_model(_circuit(q, seed)))
        for mine, other in zip(dem.sample(500, seed=seed), listed.sample(500, seed=seed)):
            assert np.array_equal(mine, other)


def _memory(q=3):
    c = Circuit(2, q)
    table = {(1, 0): .01, (0, 1): .02, (1, 1): .003}
    for r in range(3):
        c.add_gate("N1", 0, pauli_probs=table)
        c.add_gate("CNOT", 0, 1)
        c.add_gate("CNOT_INV", 0, 1)
        c.add_gate("N2", 0, 1, pauli_probs={(1, 0, q - 1, 0): .01, (0, 1, 1, 1): .01})
        c.add_gate("M", 1)
        c.add_gate("DETECTOR", expr=f"rec[{r}]" + (f" - rec[{r - 1}]" if r else ""))
    c.add_gate("M", 0)
    c.add_gate("LOGICAL_OBSERVABLE", expr="rec[3]")
    return c, table


def test_an_edited_table_or_circuit_counts():
    c, table = _memory()
    first = [_key(_model(c)) for _ in range(3)]
    assert first[0] == first[1] == first[2]
    table[2, 2] = .1                    # add_gate has copied it
    assert _key(_model(c)) == first[0]
    gate = next(gate for gate in c.operations if gate.params and gate.params.get("pauli_probs"))
    gate.params["pauli_probs"][2, 2] = .1
    assert _key(_model(c)) == _key(_without(lambda: _model(c))) != first[0]
    c.add_gate("N1", 0, pauli_probs=table)
    c.add_gate("M", 0)
    c.add_gate("DETECTOR", expr="rec[4] - rec[3]")
    assert _key(_model(c)) == _key(_without(lambda: _model(c)))


def test_one_dict_in_gates_on_one_and_on_two_qudits():
    table = {(np.int64(a), 1): .005 for a in range(3)} | {(a, 1): .001 for a in range(3, 101)}
    dist = np.full(16, 1 / 16)

    def outcome(q, first, second):
        c = Circuit(2, q)
        c.add_gate("N1", 0, prob=.1)
        c.add_gate("N2", 0, 1, prob=.1)
        c.add_gate("N2", 0, 1, prob=.1)
        c.add_gate("M", 0)
        c.add_gate("DETECTOR", expr="rec[0]")
        gates = [gate for gate in c.operations if gate.params and "prob" in gate.params]
        for gate, params in zip(gates, (first, second, second)):
            if params is not None:
                gate.params = params
        return _result(lambda: _key(_model(c)))
    for q, first, second in ((101, {"pauli_probs": table}, None), (101, {"pauli_probs": table}, {"pauli_probs": table}),
                             (2, None, {"prob_dist": dist}), (2, {"pauli_probs": dist}, {"prob_dist": dist}),
                             (2, {"prob": .1}, {"pauli_probs": dist})):
        assert outcome(q, first, second) == _without(lambda: outcome(q, first, second))


def test_an_edited_model_counts():
    c, _ = _memory()
    made = _model(c).to_lines(approximate=True)
    dem = _model(c)
    del dem.mechanisms[0]
    for m in dem.mechanisms:
        if m.table is not None:
            m.table = PauliTable(m.table.num_coords, m.table.coefficients, m.table.probabilities / 2)
            m.probability = m.table.probability
    mine = _key(dem.to_lines(approximate=True))
    assert mine == _without(lambda: _key(dem.to_lines(approximate=True))) != _key(made)
    dem = _model(c)
    dem.dimension = 2                   # the tables hold a 2
    with pytest.raises(ValueError):
        dem.to_lines(approximate=True)


def test_wrong_tables_of_a_list_raise_the_same_errors():
    def changed(change):
        dem = _model(_memory()[0])
        change(next(m for m in dem.mechanisms if m.table is not None))
        return dem

    def other_total(m):
        m.probability = .5

    def one_generator_less(m):
        m.generators = m.generators[:-1]

    def no_residue(m):
        m.table = PauliTable(m.table.num_coords, m.table.coefficients + 5, m.table.probabilities)

    for change in (other_total, one_generator_less, no_residue):
        for work in (lambda d: d.to_lines(approximate=True), lambda d: d.to_generator_lines(approximate=True)):
            mine = _result(lambda: work(changed(change)))
            assert mine[0] is ValueError
            assert mine == _without(lambda: _result(lambda: work(changed(change))))


def test_copies_and_pickles():
    c, _ = _memory()
    expected = _key(_model(c))
    for make in (copy.copy, copy.deepcopy, lambda d: pickle.loads(pickle.dumps(d))):
        dem = _model(c)
        other = make(dem)
        assert _key(other) == _key(dem) == expected
        if make is not copy.copy:       # which shares the list
            other.mechanisms.pop()
            assert _key(dem) == expected
    dem = _model(c)
    assert dem == _model(c)


def test_tables_are_shared_as_in_the_list():
    c, _ = _memory()
    dem = _model(c)
    store = dem.__dict__["mechanisms"]
    assert type(store) is TableStore and isinstance(store, ModelStore)
    assert len(store.tables.width) == len({id(m.table) for m in dem.mechanisms if m.table is not None})


def test_threads_read_one_model():
    dem = _model(_circuit(5, 3))
    expected = _key(_model(_circuit(5, 3)).to_lines(approximate=True)), _key(_model(_circuit(5, 3)))
    found, start = [], threading.Barrier(8)

    def work(i):
        start.wait()
        found.append(_key(dem.to_lines(approximate=True)) == expected[0] if i % 2 else _key(dem) == expected[1])
    threads = [threading.Thread(target=work, args=(i,)) for i in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert found == [True] * 8


def test_no_numba():
    code = """
        import sys
        from tests.test_table_store import _circuit, _model
        for q in (2, 3, 257, 2147483647):
            dem = _model(_circuit(q, 1))
            assert type(dem.__dict__["mechanisms"]).__name__ == "TableStore"
            dem.to_generator_lines(approximate=True)
            if q < 300:
                dem.to_lines(approximate=True)
                dem._line_arrays(True)
        assert "numba" not in sys.modules
    """
    subprocess.run([sys.executable, "-c", textwrap.dedent(code)], check=True, timeout=120)


def _same_plan(made, expected):
    for name in expected._fields:
        x, y = getattr(made, name), getattr(expected, name)
        if isinstance(y, np.ndarray):
            assert (x.dtype, x.shape) == (y.dtype, y.shape) and np.array_equal(x, y), name
        else:
            assert x == y, name


def _check_sampler(make):
    """The plans and the alias tables of a model against those of the same model with a list. Returns the plan."""
    dem, listed = make(), _listed(make())
    store = dem.__dict__["mechanisms"]
    assert type(store) is TableStore and type(listed.__dict__["mechanisms"]) is list
    for counts in (False, True):
        plan, expected = build_plan(dem, counts), build_plan(listed, counts)
        _same_plan(plan, expected)
    _same_plan(build_fired_plan(dem, plan), build_fired_plan(listed, expected))
    for x, y in zip(dem._table_arrays(mixed=True), listed._table_arrays(mixed=True), strict=True):
        assert x.dtype == y.dtype and np.array_equal(x, y)
    return plan


@pytest.mark.parametrize("q", PRIMES + COMPOSITE)
def test_sampler_plans_are_those_of_the_python_code(q):
    choices = 0
    for seed in range(30):
        c = _circuit(q, seed)
        if type(_model(c).__dict__["mechanisms"]) is TableStore:
            choices += len(_check_sampler(lambda: _model(c, merge=seed % 2 == 0)).choices)
    assert choices


@pytest.mark.parametrize("q", [2, 3, 2147483647, 6, 2147483646])
@pytest.mark.parametrize("rates", [[1e-5] * 3, [2.0 ** -20, 1e-12], [.25] * 4, [1.0], [1e-25, .1], [1 - 2.0 ** -40], [5e-324, .5], [1 / 3, 2 / 3 - 2.0 ** -53],
                                   [.3, .3, .3], [1 / 3, 1 / 3, 1 / 3], [.999, 1e-9]])
def test_sampler_plans_of_rates_at_the_edge(q, rates):
    """Sums of 1 or close to it, probabilities that fill 126 bits or more, and rows that no detector sees."""
    for keys in ([(0, 1), (1, 0), (1, 1), (0, q - 1)], [(1, 1, 0, 0), (0, 0, 1, 0), (1, 0, 1, 1), (0, 1, 0, 1)]):
        table = dict(zip(keys, rates))
        if math.fsum(table.values()) > 1 or len(table) != len(rates) and q == 2:
            continue

        def make():
            c = Circuit(3, q)
            c.add_gate("N1" if len(keys[0]) == 2 else "N2", *range(len(keys[0]) // 2), pauli_probs=table)
            c.add_gate("N1", 2, pauli_probs={(0, 1): .125})      # nobody sees it
            c.add_gate("CNOT", 0, 1)
            for i in range(2):
                c.add_gate("M", i)
                c.add_gate("DETECTOR", expr=f"rec[{i}]")
            return _model(c)
        # The detectors see no row of some of these tables.
        if type(make().__dict__["mechanisms"]) is TableStore:
            _check_sampler(make)


def _drawn(sampler):
    return [*sampler.sample(1), *sampler.sample(1500), *sampler.sample(700, return_fired=True)[:2], *sampler.sample(3),
            *(part for part in sampler.sample(300, return_fired=True)[2])]


@pytest.mark.parametrize("q", [2, 3, 2147483647, 6, 2147483646])
def test_samples_are_those_of_a_list(q):
    for seed in range(8):
        dem = _model(_circuit(q, seed))
        sampler = dem.compile_sampler(7)
        listed = _listed(_model(_circuit(q, seed))).compile_sampler(7)
        # The sampler keeps the model that it was made of.
        dem.mechanisms.clear()
        for x, y in zip(_drawn(sampler), _drawn(listed), strict=True):
            assert np.array_equal(x, y) and x.dtype == y.dtype
        dem = _model(_circuit(q, seed))
        for x, y in zip(dem.sample(900, seed=3), _listed(_model(_circuit(q, seed))).sample(900, seed=3)):
            assert np.array_equal(x, y)
        assert type(dem.__dict__["mechanisms"]) is not TableStore or not dem.__dict__["mechanisms"].tables.made
        drawn = []
        for made in (_model(_circuit(q, seed)), _listed(_model(_circuit(q, seed)))):
            sampler = made.compile_sampler(3)
            fired = sampler.sample(60, return_fired=True)[2]
            drawn.append([*sampler.apply_fired(fired), *sampler.sample_with_fault_count(1, 40)[:2]])
        for x, y in zip(*drawn, strict=True):
            assert np.array_equal(x, y)


def test_threads_sample_one_model():
    for q in (2, 3, 6):
        expected = _listed(_model(_circuit(q, 3))).compile_sampler(4).sample(2000)
        dem = _model(_circuit(q, 3))
        found = []
        start = threading.Barrier(6)

        def work(number, dem=dem, found=found, start=start):
            start.wait()
            if number == 5:
                len(dem.mechanisms)
            found.append(dem.compile_sampler(4).sample(2000))

        threads = [threading.Thread(target=work, args=(number,)) for number in range(6)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        assert len(found) == 6
        for made in found:
            assert all(np.array_equal(x, y) for x, y in zip(made, expected, strict=True))


@pytest.mark.parametrize("q", [2, 3, 6])
def test_merge_can_be_any_truth_value(q):
    for merge in (0, 1):
        assert _key(_model(_circuit(q, 2), merge=merge)) == _key(_model(_circuit(q, 2), merge=bool(merge)))


def test_a_sampler_of_another_dimension_checks_the_tables():
    for q, other in ((5, 3), (3, 5), (2, 3)):
        results = []
        for made in (_model(_circuit(q, 4)), _listed(_model(_circuit(q, 4)))):
            made.dimension = other
            results.append(_result(lambda: [x.tolist() for x in made.compile_sampler(1).sample(50)]))
        assert results[0] == results[1]


@pytest.mark.parametrize("q", [2, 3, 6])
@pytest.mark.parametrize("error", [ValueError, TypeError])
def test_an_error_of_the_native_stream(q, error, monkeypatch):
    def refuses(*_):
        raise error("no stream")

    expected = _listed(_model(_circuit(q, 2))).compile_sampler(5).sample(200)
    monkeypatch.setattr("sdim._dem_event_sampler.native_stream", refuses)
    made = _model(_circuit(q, 2)).compile_sampler(5).sample(200)
    assert all(np.array_equal(x, y) for x, y in zip(made, expected, strict=True))
    with pytest.raises(error, match="no stream"):
        _listed(_model(_circuit(q, 2))).compile_sampler(5)


@pytest.mark.parametrize("target", [-1, 7, 1 << 26])
def test_targets_that_a_store_does_not_take(target, monkeypatch):
    table = PauliTable(2, np.array([[0, 1], [1, 0]]), np.array([.1, .05]))
    dem = DetectorErrorModel(3, 1, 1, [ErrorMechanism(table.probability, [{0: 1}, {1: 1}], "t", table=table),
                                       ErrorMechanism(.5, [{0: 1}], "s")])
    dem.mechanisms[1].generators[0] = {target: 1}

    def lines():
        return [(m.probability, m.generators, m.source) for m in dem.to_lines(approximate=True).mechanisms]

    made = _result(lines)
    monkeypatch.setattr(DetectorErrorModel, "_lines_for_tables", lambda *_: None)
    assert made == _result(lines)


def test_samplers_need_no_numba_and_no_objects():
    code = """
        import sys
        from tests.test_table_store import _circuit, _model
        for q in (2, 3, 257, 2147483647, 6, 2147483646):
            dem = _model(_circuit(q, 1))
            sampler = dem.compile_sampler(1)
            sampler.sample(1)
            sampler.sample(1024)
            dem.sample(1024, seed=2)
            if q == 2:
                dem.compile_sampler(1).sample(1024, bit_packed=True)
            if q not in (6, 2147483646):
                fired = sampler.sample(1024, return_fired=True)[2]
                sampler.apply_fired(fired)
            dem.compile_sampler(1).sample_with_fault_count(2, 30)
            store = dem.__dict__["mechanisms"]
            assert type(store).__name__ == "TableStore" and not store.tables.made
        assert "numba" not in sys.modules
    """
    subprocess.run([sys.executable, "-c", textwrap.dedent(code)], check=True, timeout=120)


@pytest.mark.skipif(sys.platform == "win32" or threading.current_thread() is not threading.main_thread(), reason="needs a timer")
def test_ctrl_c_in_a_large_table():
    q = 47
    rates = np.full(q ** 4, 1 / q ** 4)
    c = Circuit(2, q)
    c.add_gate("N2", 0, 1, prob_dist=rates)
    for i in (0, 1):
        c.add_gate("M", i)
        c.add_gate("DETECTOR", expr=f"rec[{i}]")

    def stop(*_):
        raise KeyboardInterrupt
    before = signal.signal(signal.SIGALRM, stop)
    try:
        for after in (.05, .2, .4):
            signal.setitimer(signal.ITIMER_REAL, after)
            start = time.perf_counter()
            try:
                DetectorErrorModel.from_circuit(c).to_generator_lines(approximate=True)
            except KeyboardInterrupt:
                assert time.perf_counter() - start < after + 2
            signal.setitimer(signal.ITIMER_REAL, 0)
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, before)
