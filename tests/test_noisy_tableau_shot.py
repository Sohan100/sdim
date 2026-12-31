"""
One tableau shot with noise in sdim._native (TableauRunner.lazy_shot with Program._noise_draws): the outcomes, results,
tableau and both generators end as with the numba loop and with the gate-by-gate loop, for every noise gate, and the
first shot of a process does not load numba.
"""
import copy
import random
import subprocess
import sys

import numpy as np
import pytest

from sdim import Circuit, Program, _backend, _circuit_core, _object_shot, program
from sdim.tableau import tableau_runner

native = _backend._native()
pytestmark = pytest.mark.skipif(native is None or not tableau_runner.JIT_ENABLED,
                                reason="needs the C++ extension and the JIT")
DIMENSIONS = [2, 3, 5, 7, 65537, 2147483629]
ONE = ["I", "X", "X_INV", "Z", "Z_INV", "H", "H_INV", "P", "P_INV"]
TWO = ["CNOT", "CNOT_INV", "CZ", "CZ_INV", "SWAP"]


def add_noise(c, rng, q, n):
    a, b = rng.sample(range(n), 2)
    kind = rng.randrange(8 if q <= 3 else 7)
    if kind < 3:
        c.add_gate("N1", rng.sample(range(n), rng.randint(1, n)), prob=rng.choice([0, 0.3, 1]), noise_channel="dfp"[kind])
    elif kind == 3:
        c.add_gate("N2", a, b, prob=rng.choice([0, 0.5, 1]))
    elif kind == 4:
        c.add_gate("N1", a, pauli_probs={(1, 0): 0.2, (q - 1, 1): 0.3, (0, 1): 0.1})
    elif kind == 5:
        c.add_gate("N2", a, b, pauli_probs={(1, 0, 0, q - 1): 0.4, (0, 0, 1, 1): 0.3})
    elif kind == 6:
        c.add_gate("N1", a, pauli_probs={"X*": 0.4, "Z*": 0.3})
        c.add_gate("N2", a, b, pauli_probs={"X*,Z*": 0.4, "Z*,X*": 0.2})
    else:
        dist = [rng.random() for _ in range(q ** 4)]
        c.add_gate("N2", a, b, prob_dist=[x / sum(dist) for x in dist])


def noisy(q, seed, length=None):
    rng = random.Random(seed)
    n = rng.choice([2, 3, 7, 9, 66] if seed % 4 == 0 else [2, 3, 5, 8])
    c = Circuit(n, q)
    for _ in range(length or rng.choice([4, 30, 120])):
        r = rng.random()
        if r < 0.3:
            add_noise(c, rng, q, n)
        elif r < 0.5:
            c.add_gate(rng.choice(["M", "M_X", "RESET"]), rng.sample(range(n), rng.randint(1, n)))
        elif r < 0.75:
            c.add_gate(rng.choice(ONE), rng.sample(range(n), rng.randint(1, n)))
        elif r < 0.95:
            c.add_gate(rng.choice(TWO), *rng.sample(range(n), 2))
        elif q > 2:
            c.add_gate("MUL", rng.randrange(n), scalar=rng.randrange(1, min(q, 1000)))
        else:
            c.add_gate("TICK")
    add_noise(c, rng, q, n)
    c.add_gate("M", list(range(n)))
    return c


def outcome(p, call):
    """What the shots return or raise, then the tableau, the results and the state of both generators."""
    try:
        out = p.sample_measurements(1, method="tableau") if call == "sample" else p.simulate(shots=1)
        out = (out.dtype, out.shape, out.tobytes()) if call == "sample" else out
    except Exception as error:
        out = type(error), str(error)
    t = p.stabilizer_tableau
    arrays = (t.x_block, t.z_block, t.phase_vector, t.destab_x_block, t.destab_z_block, t.destab_phase_vector)
    # An error can leave entries that are not reduced yet.
    order = 4 if t.dimension == 2 else t.dimension
    tableau = [(a.dtype, a.shape, (a % (t.dimension if a.ndim == 2 else order)).tobytes()) for a in arrays]
    return out, tableau, p.measurement_results, random.getstate(), np.random.get_state()[1].tobytes(), np.random.get_state()[2:]


def shots(circuit, seed, how, call, monkeypatch, count=2, start=None):
    """`count` shots of one Program by 'object' (the engine that runs the object of the circuit), 'native', 'numba' or 'gates', and whether
    each of the first two took its noise."""
    ran = []
    with monkeypatch.context() as m:
        run = _object_shot.tableau_shot
        if how == "object":
            m.setattr(_object_shot, "tableau_shot", lambda *a: (done := run(*a), ran.append(done is not None))[0])
        else:
            m.setattr(_object_shot, "tableau_shot", lambda *_: None)
        if how == "native":
            for name in ("run_lazy_shot", "run_lazy_results", "_native_records"):
                kept = getattr(tableau_runner.TableauRunner, name)
                m.setattr(tableau_runner.TableauRunner, name,
                          lambda self, *a, _kept=kept, **k: ran.append(k.get("noise") is not None) or _kept(self, *a, **k))
        elif how != "object":
            m.setattr(tableau_runner, "_NATIVE_RUN", False)
            for name in ("_MIN_WORK", "_MIN_WORK_NOISY", "_MIN_PER_SHOT"):
                m.setattr(tableau_runner, name, 0)
        if how == "gates":
            m.setattr(tableau_runner.TableauRunner, "compile", classmethod(lambda cls, *a, **k: None))
        random.seed(seed)
        np.random.seed(seed)
        p = Program(circuit) if start is None else Program(circuit, copy.deepcopy(start))
        return [outcome(p, call) for _ in range(count)], ran


@pytest.mark.parametrize("call", ["sample", "simulate"])
@pytest.mark.parametrize("q", DIMENSIONS)
def test_a_noisy_shot_is_the_same_on_every_path(q, call, monkeypatch):
    for seed in range(24):
        got, ran = shots(noisy(q, seed), seed, "native", call, monkeypatch)
        assert ran == [True, True]
        assert (got, ran) == shots(noisy(q, seed), seed, "object", call, monkeypatch)
        assert got == shots(noisy(q, seed), seed, "numba", call, monkeypatch)[0]
        assert got == shots(noisy(q, seed), seed, "gates", call, monkeypatch)[0]


@pytest.mark.parametrize("q", DIMENSIONS)
def test_a_noisy_shot_from_another_tableau_is_the_same_on_every_path(q, monkeypatch):
    for seed in range(1, 12):
        make = lambda: noisy(q, seed, 40)  # noqa: E731, B023
        first = Program(make())
        random.seed(seed)
        first.simulate(shots=1)
        start = first.stabilizer_tableau
        for call in ("sample", "simulate"):
            got, ran = shots(make(), seed, "native", call, monkeypatch, start=start)
            assert ran == [True, True]
            assert got == shots(make(), seed, "object", call, monkeypatch, start=start)[0]
            assert got == shots(make(), seed, "numba", call, monkeypatch, start=start)[0]
            assert got == shots(make(), seed, "gates", call, monkeypatch, start=start)[0]


@pytest.mark.parametrize("q", [2, 3])
def test_a_noise_draw_that_raises_leaves_what_the_gate_loop_leaves(q, monkeypatch):
    def failing(limit):
        kept, left = random.uniform, [limit]

        def uniform(a, b):
            left[0] -= 1
            if left[0] < 0:
                raise RuntimeError("no more draws")
            return kept(a, b)
        return uniform

    for call in ("sample", "simulate"):
        for limit in (0, 3, 11):
            found = []
            for how in ("object", "native", "numba", "gates"):
                c = Circuit(4, q)
                for k in range(6):
                    c.add_gate("H", [0, 2])
                    c.add_gate("CNOT", [0, 2], [1, 3])
                    c.add_gate("N1", [0, 1, 2], prob=0.7, noise_channel="d")
                    c.add_gate("M", [0, 1])
                with monkeypatch.context() as m:
                    m.setattr(random, "uniform", failing(limit))
                    found.append(shots(c, 5, how, call, monkeypatch, count=1)[0])
            assert found[0][0][0] == (RuntimeError, "no more draws")
            assert found[0] == found[1] == found[2] == found[3]


def test_changed_gates_are_called_as_before(monkeypatch):
    calls = []

    class Counting(Program):
        def apply_gate(self, instruc):
            calls.append(instruc.gate_id)
            return super().apply_gate(instruc)

    def circuit():
        c = Circuit(3, 3)
        c.add_gate("H", [0, 1, 2])
        c.add_gate("N1", [0, 1, 2], prob=1, noise_channel="f")
        c.add_gate("M", [0, 1, 2])
        return c

    assert Program(circuit())._native_noise() and not Counting(circuit())._native_noise()
    random.seed(1)
    want = Program(circuit()).sample_measurements(1, method="tableau")
    random.seed(1)
    assert np.array_equal(Counting(circuit()).sample_measurements(1, method="tableau"), want) and calls.count(17) == 3
    seen = []
    monkeypatch.setitem(program.GATE_FUNCTIONS, 17, lambda *a: seen.append(a))
    Program(circuit()).sample_measurements(1, method="tableau")
    assert len(seen) == 3


def test_what_a_noise_draw_may_return():
    x, codes = np.zeros(2, dtype=np.int64), tableau_runner._BIT_CODES
    ops = np.array([[tableau_runner._NOISE, 0, 1, 0, 0], [tableau_runner._MEASURE, 0, 0, 0, 0],
                    [tableau_runner._MEASURE, 1, 0, 0, 0]], dtype=np.int64)
    for q, shot in ((2, native.BitsShot), (5, lambda n: native.DenseShot(n, 5))):
        def run(noise):
            values = x.copy()
            shot(2).run(ops, codes, x.copy(), values, np.zeros(2, dtype=bool), random.choice, None, noise)
            return values.tolist()
        assert run(None) == run(lambda row: None) == run(lambda row: (0, 1)) == [0, 0]
        assert run(lambda row: (1, 0)) == [1, 0] and run(lambda row: (0, 1, 1 - q, 0)) == [0, 1]
        for bad in ([1, 0], (1,), (1, 0, 0), 1):
            with pytest.raises(TypeError):
                run(lambda row: bad)
        with pytest.raises(TypeError):
            run(lambda row: ("1", 0))


@pytest.mark.parametrize("q", [2, 3])
def test_the_first_noisy_shot_loads_no_numba(q):
    code = f"""
import sys
from sdim import Circuit, Program
c = Circuit(40, {q})
for _ in range(20):
    c.add_gate("H", list(range(40)))
    c.add_gate("N1", list(range(40)), prob=0.1, noise_channel="d")
    c.add_gate("CNOT", list(range(20)), list(range(20, 40)))
    c.add_gate("N2", list(range(20)), list(range(20, 40)), prob=0.1)
    c.add_gate("M", list(range(40)))
p = Program(c)
p.sample_measurements(1, method="tableau")
p.simulate(shots=1)
p.stabilizer_tableau
print("numba" in sys.modules)
"""
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout.split()
    assert out == ["False"]
