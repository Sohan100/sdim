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
from sdim.dem import DetectorErrorModel, PauliTable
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
