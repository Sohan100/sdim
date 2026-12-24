"""The records of the forward frame sampler with the reference shot from the object of the circuit are those with a tableau."""
import pathlib
import random
import sys

import numpy as np
import pytest

from sdim import Circuit, Program, _backend, _circuit_core, _frame_forward, read_circuit, write_circuit

sys.path.insert(0, str(pathlib.Path(__file__).parent))

from test_noisy_core_shot import PRIMES, random_circuit  # noqa: E402

pytestmark = pytest.mark.skipif(not _backend.native_available(), reason="needs the extension")


@pytest.fixture(autouse=True)
def events(monkeypatch):
    monkeypatch.setenv("SDIM_FRAME_EVENTS", "1")
    monkeypatch.delenv("SDIM_RECORD_FILLS", raising=False)
    # The forward frame sampler only knows the factor of MUL as a=.
    factor = _frame_forward._Kinds.factor
    monkeypatch.setattr(_frame_forward._Kinds, "factor", lambda self, params: factor(self, {"a": params.get("scalar"), **params}))


def told(make, shots, options):
    """Two calls, what the program then has, and both generators."""
    random.seed(shots)
    np.random.seed(shots)
    program, out = Program(make()), []
    for _ in range(2):
        rows = program.sample_measurements(shots, **options)
        out.append((rows.dtype, rows.shape, rows.tobytes()))
    out += [repr(program.measurement_results), random.getstate(), np.random.get_state()[1].tobytes(), np.random.get_state()[2:]]
    tableau = program.stabilizer_tableau
    out.append({name: np.asarray(value).tolist() for name, value in vars(tableau).items() if isinstance(value, np.ndarray)})
    return out


def both(make, shots, options, monkeypatch):
    """`told` with the object and without it, and how many reference shots the object gave."""
    given, kept = [], _circuit_core.reference_records

    def counted(*args):
        given.append(kept(*args))
        return given[-1]

    with monkeypatch.context() as m:
        m.setattr(_circuit_core, "reference_records", counted)
        new = told(make, shots, options)
    with monkeypatch.context() as m:
        m.setattr(_frame_forward, "_reference_of", lambda *_: None)
        old = told(make, shots, options)
    return new, old, sum(x is not None for x in given)


@pytest.mark.parametrize("q", PRIMES)
def test_the_same_rows(q, monkeypatch, tmp_path):
    monkeypatch.setattr("sdim.circuit_io._SMALL_TEXT", 0)
    used = 0
    for seed in range(12):
        def make(seed=seed):
            return random_circuit(random.Random(seed), q, 5, 60, seed % 2 == 1)

        path = str(tmp_path / f"{seed}.chp")
        write_circuit(make(), path)
        for shots, options in ((1, {}), (70, {"bit_packed": True} if q == 2 else {})):
            for one in make, lambda path=path: read_circuit(path):
                new, old, count = both(one, shots, options, monkeypatch)
                assert new == old
                used += count
    assert used > 40


def test_the_results_wait(monkeypatch):
    circuit = random_circuit(random.Random(1), 3, 4, 40)
    circuit.add_gate("M", [0, 1])
    program = Program(circuit)
    program.sample_measurements(2)
    pending = program._pending_reference
    assert type(pending) is _frame_forward.PendingFrame and program._measurement_results is None
    reference = _circuit_core.reference_records(_circuit_core.held_core(circuit)[0], pending.seed)
    circuit.add_gate("X", 0)            # which the shot doesn't have
    assert reference.tolist() == pending.values(program.measurement_results).tolist()


def test_calls_that_the_tableau_keeps(monkeypatch):
    """Another start, another drawing function, two circuits and a composite dimension."""
    def make():
        return random_circuit(random.Random(4), 3, 4, 40)

    def called(*_):
        raise AssertionError

    circuit = make()
    core = _circuit_core.held_core(circuit)[0]
    monkeypatch.setattr(_circuit_core, "measurement_outcome", lambda d: 0)
    assert _circuit_core.reference_records(core, 5) is None
    monkeypatch.setattr(_circuit_core, "reference_records", called)
    two = Program(make())
    two.append_circuit(make())
    two.sample_measurements(3)
    other = Circuit(2, 6)
    other.add_gate("H", 0)
    other.add_gate("M", [0, 1])
    Program(other).sample_measurements(3)
    program = Program(make())
    program.simulate(shots=1)
    Program(make(), program.stabilizer_tableau).sample_measurements(3)
