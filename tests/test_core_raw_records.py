"""The records of the forward frame sampler with the reference shot from the object of the circuit are those with a tableau."""
import pathlib
import pickle
import random
import sys

import numpy as np
import pytest

from sdim import Circuit, Program, _backend, _circuit_core, _frame_forward, _streams, read_circuit, write_circuit
from sdim._core_reference import PendingShot
from sdim.stim_io import from_stim

sys.path.insert(0, str(pathlib.Path(__file__).parent))

from test_noisy_core_shot import PRIMES, random_circuit  # noqa: E402

pytestmark = pytest.mark.skipif(not _backend.native_available(), reason="needs the extension")


@pytest.fixture(autouse=True)
def events(monkeypatch):
    monkeypatch.setattr(_streams, "EVENTS", True)
    monkeypatch.setattr(_frame_forward, "_LONG", -1)        # else short circuits go to sdim._measurement_records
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
    """`told` with the object, with its reference shot alone and without it, and how many calls it took."""
    given, kept = [], _circuit_core.object_plan

    def counted(*args):
        given.append(kept(*args))
        return given[-1]

    with monkeypatch.context() as m:
        m.setattr(_circuit_core, "object_plan", counted)
        new = told(make, shots, options)
    with monkeypatch.context() as m:
        m.setattr(_circuit_core, "object_plan", lambda *_: None)
        half = told(make, shots, options)
        m.setattr(_frame_forward, "_reference_of", lambda *_: None)
        old = told(make, shots, options)
    assert half == old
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
        for shots, options in ((1, {}), (70, {"bit_packed": True} if q == 2 else {}), (1500, {"dtype": np.int64})):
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
    assert type(pending) is PendingShot and program._measurement_results is None
    reference = _circuit_core.reference_records(_circuit_core.held_core(circuit)[0], pending.seed)
    circuit.add_gate("X", 0)            # which the shot doesn't have
    circuit.add_gate("M", 0)
    results = [x.measurement_value for one in program.measurement_results for rounds in one for x in rounds]
    assert sorted(results) == sorted(reference.tolist())
    assert program.sample_measurements(2).shape == (2, len(reference) + 1)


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


@pytest.mark.parametrize("q", [2, 3, 7, 127, 251, 256, 257, 65521, 2147483629])
def test_a_reference_is_added_in_every_type(q):
    rng = np.random.default_rng(q)
    reference = rng.integers(0, q, 67)
    reference[:3] = 0, q - 1, 0
    for dtype in (np.uint8, np.int8, np.uint16, np.int16, np.uint32, np.int32, np.uint64, np.int64):
        if q - 1 > np.iinfo(dtype).max:
            continue
        for isa in _backend.native_supported_isas():
            rows = rng.integers(0, q, (9, 67)).astype(dtype)
            rows[0], rows[1] = 0, q - 1
            want = ((rows.astype(np.int64) + reference) % q).astype(dtype)
            _backend._native().add_reference(rows, reference, q, isa)
            assert (rows == want).all()


def test_a_reference_that_does_not_fit():
    add = _backend._native().add_reference
    rows, isa = np.zeros((2, 3), np.uint8), _backend.native_isa()
    for args in ((rows, np.zeros(2, np.int64), 3, isa), (rows, np.full(3, 3, np.int64), 3, isa), (rows, np.full(3, -1, np.int64), 3, isa), (rows, np.zeros(3, np.int64), 257, isa),
                 (rows, np.zeros(3, np.int64), 0, isa), (rows, np.zeros(3, np.int64), 3, "none"), (rows[0], np.zeros(3, np.int64), 3, isa)):
        with pytest.raises(ValueError, match="add_reference"):
            add(*args)
    assert not rows.any()


@pytest.mark.parametrize("dtype", [np.uint8, np.int8, np.uint16, np.int32, np.int64])
def test_records_of_every_type(dtype, monkeypatch):
    make = lambda: random_circuit(random.Random(2), 5, 4, 60)      # noqa: E731
    want = told(make, 1300, {"dtype": np.int64})[0][2]
    random.seed(1300)
    np.random.seed(1300)
    rows = Program(make()).sample_measurements(1300, dtype=dtype)
    assert rows.dtype == dtype and rows.astype(np.int64).tobytes() == want


def test_every_width_of_a_run(monkeypatch, tmp_path):
    """The rows don't depend on where a call begins, on the shots taken together, or on the threads."""
    for q in 2, 3, 7, 257, 65537:
        monkeypatch.setattr("sdim.circuit_io._SMALL_TEXT", 0)
        write_circuit(random_circuit(random.Random(q), q, 6, 400, True), str(tmp_path / "c.chp"))
        circuit = read_circuit(str(tmp_path / "c.chp"))         # whose tables nobody can change
        core, plan = _circuit_core.object_plan(circuit, 6, False)
        old = _frame_forward.plan_of([circuit], 6, q, records=True)
        assert plan.of_core and plan.shots == old.shots and plan.records == old.records
        want = np.empty((2100, plan.records), np.uint32)
        source = _frame_forward.ForwardShots(old, 11, 2100)
        source.fill((0, 2100), (want, want[:, :0]), False)
        for isa in _backend.native_supported_isas():
            for most in 1, 1 << 40:
                monkeypatch.setattr(_frame_forward, "_MOST_EVENTS", most)
                for first, count, threads in (0, 2100, 1), (0, 2100, 3), (5, 3, 1), (63, 130, 1), (512, 1000, 2), (1999, 101, 1):
                    rows = np.full((count, plan.records), 77, np.uint32)
                    source = _frame_forward.ForwardShots(plan, 11, 2100, isa=isa)
                    source.fill((first, count), (rows, rows[:, :0]), False, threads)
                    assert (rows == want[first:first + count]).all()
                    if q == 2:
                        packed = np.full((count, (plan.records + 7) // 8), 77, np.uint8)
                        source.fill((first, count), (packed, packed[:, :0]), True, threads)
                        assert (packed == np.packbits(want[first:first + count].astype(np.uint8), axis=1, bitorder="little")).all()


def test_more_records_than_one_window(monkeypatch):
    for q in 2, 5:
        def make(q=q):
            circuit = Circuit(4, q)
            for k in range(5000):
                circuit.add_gate("H", k % 4)
                circuit.add_gate("N1", k % 4, prob=0.1, noise_channel="d")
                circuit.add_gate(("M", "M_X", "RESET")[k % 3], [k % 4, (k + 1) % 4])
            return circuit

        for shots, options in ((3, {}), (600, {"bit_packed": True} if q == 2 else {})):
            new, old, used = both(make, shots, options, monkeypatch)
            assert new[:2] == old[:2] and used


def test_long_loops_do_not_fill_the_arrays():
    from sdim.stim_io import from_stim

    circuit = from_stim("R 0 1 2\nREPEAT 200000 {\n    CX 0 1 1 2\n    DEPOLARIZE1(0.001) 0 1 2\n    MR 1\n}\nM 0 2\n")
    rows = Program(circuit).sample_measurements(4, bit_packed=True)
    store = circuit.__dict__["operations"]
    assert rows.shape == (4, 50001) and store.folded and len(store.rows) < 32 * 20


@pytest.mark.parametrize("q", [2, 3, 257])
def test_a_long_circuit_gives_the_same_rows_in_every_form(q, monkeypatch, tmp_path):
    """Above _LONG operations the rows come from the forward run, and up to there from sdim._measurement_records."""
    text = "R 0 1 2\nREPEAT 40 {\nH 0\nCX 0 1 1 2\nDEPOLARIZE2(0.1) 0 1\nMR 1 2\n}\nM 0\nDETECTOR rec[-1]\n"
    looped = from_stim(text, q)
    listed = pickle.loads(pickle.dumps(looped))
    name = str(tmp_path / "c.chp")
    write_circuit(looped, name)
    size = len(listed.operations)
    copied = pickle.loads(pickle.dumps(Program(from_stim(text, q))))        # with its start as a tableau
    forms = lambda: [Program(from_stim(text, q)), Program(listed), Program(read_circuit(name)), Program(from_stim(text, q).copy()), copied]
    rows = {}
    for limit in size, size - 1:
        monkeypatch.setattr(_frame_forward, "_LONG", limit)
        assert [_frame_forward.is_long(p.circuits) for p in forms()] == [limit < size] * 5
        for shots in 1, 5, 700:
            for resets in True, False:
                made = []
                for program in forms():
                    random.seed(3)
                    np.random.seed(3)
                    made.append([program.sample_measurements(shots, _reset_columns=resets) for _ in range(2)])
                    assert (type(program.__dict__.get("_record_plan")) is tuple) <= (limit == size)
                assert all((a == b).all() for other in made[1:] for a, b in zip(made[0], other))
                rows[limit, shots, resets] = made[0]
        assert all((a[:, columns(looped)] == b).all() for shots in (1, 5, 700)
                   for a, b in zip(rows[limit, shots, True], rows[limit, shots, False]))
    assert (rows[size, 700, True][0] != rows[size - 1, 700, True][0]).any()


def columns(circuit):
    """The columns of the M and M_X outcomes among all."""
    names = [op.gate_name for op in circuit.copy().operations if op.gate_name in ("M", "M_X", "RESET")]
    return [i for i, name in enumerate(names) if name != "RESET"]
