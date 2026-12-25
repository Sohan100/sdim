"""
The reference shot of a program whose circuit holds loops: the same outcomes, draws, results and tableau as
the run of every round, whether or not the rounds draw outcomes.
"""
import copy
import pickle
import random

import numpy as np
import pytest

from sdim import Circuit, Program
from sdim import _backend, _folded_reference
from sdim import circuit as circuit_module
from sdim import program as program_module
from sdim.tableau import tableau_runner

DIMENSIONS = [2, 3, 5, 7, 65537, 2147483629]
NATIVE = _backend._native() is not None and hasattr(_backend._native(), "store_sums")
pytestmark = pytest.mark.skipif(not NATIVE, reason="needs the native extension")
needs_jit = pytest.mark.skipif(not tableau_runner.JIT_ENABLED, reason="the first shot reads loops only with numba's JIT")


@pytest.fixture(autouse=True)
def _every_loop(monkeypatch):
    """Loops of any size are kept, and the folded shot is tried for all of them."""
    monkeypatch.setattr(circuit_module, "_SMALL_CALLS", -1)
    monkeypatch.setattr(_folded_reference, "_MIN_OPERATIONS", 0)
    monkeypatch.setattr(_folded_reference, "_FOLD", 1)
    monkeypatch.setattr(_folded_reference, "_PAYS", 0)
    monkeypatch.setattr(_folded_reference, "_LOOKS", 64)
    monkeypatch.setattr(tableau_runner, "_MIN_WORK", 0)
    monkeypatch.setattr(tableau_runner, "_MIN_PER_SHOT", 0)


@pytest.fixture
def folded(monkeypatch):
    """Per reference shot None where the operations were written out, else whether a rule gave the rounds."""
    used = []
    run = Program._looped_reference

    def spy(self, *args):
        shot = run(self, *args)
        used.append(None if shot is None else type(vars(self)["_lazy_tableau"].shot) is _folded_reference._LateShot)
        return shot
    monkeypatch.setattr(Program, "_looped_reference", spy)
    return used


def _code(d: int, rounds: int, reset: bool = True) -> Circuit:
    """Rounds that measure XX and ZZ on two qudits: random outcomes in the first one alone."""
    start, body = Circuit(4, d), Circuit(4, d)
    start.add_gate("H", 0)
    start.add_gate("N1", 0, prob=0.1, noise_channel="d")
    start.add_gate("M", [2, 3])
    body.add_gate("CNOT", 0, 2)
    body.add_gate("CNOT_INV", 1, 2)
    body.add_gate("H", 3)
    body.add_gate("CNOT", 3, 0)
    body.add_gate("CNOT", 3, 1)
    body.add_gate("H_INV", 3)
    body.add_gate("N1", [0, 1], prob=0.05, noise_channel="d")
    body.add_gate("M", [2, 3])
    if reset:
        body.add_gate("RESET", [2, 3])
        body.add_gate("DETECTOR", expr=f"rec[-1] + {d - 1}*rec[-3]")
    end = Circuit(4, d)
    end.add_gate("M", [0, 1])
    end.add_gate("LOGICAL_OBSERVABLE", expr="rec[-1] + rec[-2]")
    return start + body * rounds + end


def _random_circuit(rng, d: int, multiply: bool = True) -> Circuit:
    """Loops in a loop, with detectors that count back and one that names a record."""
    def some(length):
        c = Circuit(3, d)
        for _ in range(length):
            name = rng.choice(["H", "P", "CNOT", "CZ", "X", "Z", "M", "RESET", "M_X", "N1"])
            qudits = rng.sample(range(3), 2)
            if name in ("CNOT", "CZ"):
                c.add_gate(name, *qudits)
            elif name == "N1":
                c.add_gate(name, qudits[0], prob=0.1, noise_channel="d")
            else:
                c.add_gate(name, qudits[0])
            if rng.random() < 0.3:
                c.add_gate("DETECTOR", expr=rng.choice(["rec[-1]", f"rec[-1] + {d - 1}*rec[-3]", "2*rec[2] + rec[1]",
                                                        f"rec[-3] - rec[-2] + {d + 1}*rec[-1]"][:4 if d > 2 else 2]))
            if rng.random() < 0.2 and multiply:
                c.add_gate("X" if d == 2 else "MULTIPLY", qudits[1], **({} if d == 2 else {"a": rng.randint(1, 2)}))
        return c
    first = Circuit(3, d)
    first.add_gate("M", [0, 1, 2])
    whole = first + some(3) + (some(3) + some(rng.randint(1, 3)) * rng.randint(4, 6)) * rng.randint(4, 20) + some(2)
    whole.add_gate("M", [0, 1, 2])
    whole.add_gate("DETECTOR", expr="rec[-1] + rec[-2]")
    return whole


def _written_out(circuit) -> Circuit:
    out = Circuit(circuit.num_qudits, circuit.dimension)
    out.operations = list(copy.deepcopy(circuit).operations)
    return out


def _everything(circuit, calls: int, seed: int, tableau: bool = True) -> list:
    """What two seeded sampling calls and the program after them hold."""
    random.seed(seed)
    np.random.seed(seed)
    program = Program(circuit)
    out = []
    for call in range(calls):
        out += list(program.sample_detectors(5)) if call % 2 == 0 else [program.sample_measurements(5)]
        out.append(random.getstate())
        if tableau:
            t = program.stabilizer_tableau
            out += [t.x_block, t.z_block, t.phase_vector, t.destab_x_block, t.destab_z_block, t.destab_phase_vector]
            out.append(list(vars(t)))
        out.append([[[(r.qudit_index, r.deterministic, r.measurement_value) for r in shots] for shots in rounds]
                    for rounds in program.measurement_results])
    return out


def _assert_same(first, second):
    for a, b in zip(first, second, strict=True):
        if isinstance(a, np.ndarray):
            assert a.dtype == b.dtype
            np.testing.assert_array_equal(a, b)
        else:
            assert a == b


@pytest.mark.usefixtures("streams_of_2_0")
@needs_jit
@pytest.mark.parametrize("dimension", DIMENSIONS)
@pytest.mark.parametrize("reset", [False, True])
@pytest.mark.parametrize("rounds", [4, 5, 6, 37])
def test_rounds_without_draws(dimension, reset, rounds, folded):
    # Looked at from the first round without draws on, and a rule needs two rounds that are left.
    ruled = rounds >= (5 if reset else 6)
    for calls in (1, 3):
        # Made anew: once the list of a circuit was read, those that share its instructions are read as lists.
        circuit = _code(dimension, rounds, reset)
        found = _everything(circuit, calls, rounds)
        assert folded and set(folded) == {ruled}
        _assert_same(found, _everything(_written_out(circuit), calls, rounds))
        folded.clear()


@pytest.mark.usefixtures("streams_of_2_0")
@needs_jit
@pytest.mark.parametrize("dimension", DIMENSIONS)
@pytest.mark.parametrize("multiply", [False, True])
def test_random_circuits(dimension, multiply, folded):
    for seed in range(60):
        circuit = _random_circuit(random.Random(seed), dimension, multiply)
        _assert_same(_everything(circuit, 2, seed), _everything(_written_out(circuit), 2, seed))
    assert True in folded and (False in folded or multiply and dimension > 2)


@pytest.mark.usefixtures("streams_of_2_0")
@needs_jit
@pytest.mark.parametrize("dimension", DIMENSIONS)
def test_the_tableau_is_run_when_it_is_read(dimension, folded, monkeypatch):
    circuit = _code(dimension, 30)
    reads = []
    store = _folded_reference._LateShot.store
    monkeypatch.setattr(_folded_reference._LateShot, "store", lambda self, *a: (reads.append(1), store(self, *a))[1])
    random.seed(1)
    program = Program(circuit)
    program.sample_detectors(3)
    assert folded == [True] and not reads
    # Not the circuit as it is by then, and no draw from the generator.
    state = random.getstate()
    circuit.add_gate("H", 0)
    copied = pickle.loads(pickle.dumps(program))
    assert reads == [1] and random.getstate() == state
    circuit = _written_out(_code(dimension, 30))
    random.seed(1)
    again = Program(circuit)
    again.sample_detectors(3)
    for made in (program, copied):
        for name in ("x_block", "z_block", "phase_vector", "destab_x_block", "destab_z_block", "destab_phase_vector"):
            np.testing.assert_array_equal(getattr(made.stabilizer_tableau, name),
                                          getattr(again.stabilizer_tableau, name))


def test_a_qudit_counted_from_the_end(folded):
    circuit = _code(3, 12)
    circuit.add_gate("M", -1)
    _assert_same(_everything(circuit, 1, 2), _everything(_written_out(circuit), 1, 2))
    assert not any(folded)


@pytest.mark.usefixtures("streams_of_2_0")
@needs_jit
def test_a_short_circuit_is_run_as_before(folded, monkeypatch):
    monkeypatch.setattr(_folded_reference, "_MIN_OPERATIONS", 10_000)
    Program(_code(3, 12)).sample_detectors(1)
    assert folded == [None]


def _plan_of(circuit, monkeypatch) -> list:
    """What the frame simulator's first call is prepared with, as arrays."""
    made = []
    fused = Program._fused_reference
    with monkeypatch.context() as patch:
        patch.setattr(Program, "_fused_reference", lambda self, shots: (made.append(fused(self, shots)), made[-1])[1])
        random.seed(4)
        Program(circuit).sample_detectors(2)
    records, ir_array, info, noise_model, plan, noise, reference = made[0]
    out = [reference, records.values, records.deterministic, records.slots, records.qudit_of]
    out += [vars(plan)[name] for name in plan.__dataclass_fields__] if hasattr(plan, "__dataclass_fields__") else [
        value for name, value in vars(plan).items() if name != "_block_size"]
    out += [value for value in noise if not isinstance(value, dict)] + list(vars(noise_model).values())
    out += [info.detector_data, [f.compiled_from for f in info.detector_functions], info.total_measurements,
            info.num_detector_events, info.num_logical_operators]
    rows = program_module._DetectorProgram(info, plan.measurement_rows, plan.dimension)
    assert not rows.other[False] and not rows.other[True]
    out += [x for logical in (False, True) for x in (rows.linear[logical] or ())]
    return out


@pytest.mark.usefixtures("streams_of_2_0")
@needs_jit
@pytest.mark.parametrize("dimension", DIMENSIONS)
def test_the_plan_is_that_of_the_operations(dimension, folded, monkeypatch):
    """Array by array, against the same circuit with its loops written out in the store."""
    for seed in range(40):
        for make in (lambda: _random_circuit(random.Random(seed), dimension, False),
                     lambda: _code(dimension, 5 + seed)):
            folded.clear()
            found = _plan_of(make(), monkeypatch)
            assert folded != [None]
            with monkeypatch.context() as patch:
                patch.setattr(Program, "_looped_reference", lambda self, *args: None)
                patch.setattr(program_module, "_sums_in_range", lambda store: None)
                _assert_same(found, _plan_of(make(), monkeypatch))


@pytest.mark.parametrize("dimension", DIMENSIONS)
def test_errors_are_those_of_the_operations(dimension):
    """A record that does not exist in the first round, in a loop and after one."""
    for text, last in (("rec[-9]", "rec[0]"), ("rec[-1]", "rec[-99]"), ("rec[40]", "rec[0]"), ("rec[0", "rec[0]")):
        messages = []
        for written in (False, True):
            body, end = Circuit(1, dimension), Circuit(1, dimension)
            body.add_gate("M", 0)
            body.add_gate("DETECTOR", expr=text)
            end.add_gate("DETECTOR", expr=last)
            circuit = body * 20 + end
            with pytest.raises(Exception) as error:
                Program(_written_out(circuit) if written else circuit).sample_detectors(1)
            messages.append((type(error.value), str(error.value)))
        assert messages[0] == messages[1]


@pytest.mark.usefixtures("streams_of_2_0")
@needs_jit
def test_nothing_is_written_out(folded, monkeypatch):
    circuit = _code(3, 50_000)
    monkeypatch.setattr(circuit_module._OperationStore, "_unfold", None)
    monkeypatch.setattr(program_module, "_FIRST_CALL_CACHE_BYTES", 0)
    Program(circuit).sample_detectors(1)
    assert folded == [True]


@pytest.mark.parametrize("q", [2, 3, 5])
@pytest.mark.parametrize("nested", [False, True])
@pytest.mark.parametrize("text", ["rec[-0]", "rec[-0] + rec[-1]", "2*rec[-0]", "rec[ -0 ]", "rec[-00]",
                                  "2*rec[-0] + rec[-2]", "rec[0] + rec[-0]"])
def test_minus_zero_is_the_first_record_in_every_round(q, nested, text):
    """`rec[-0]` is `rec[0]`, record 0 of the whole circuit, and not a record of the round."""
    def make(expr, listed=False):
        body = Circuit(2, q)
        for name, *qudits in (("CNOT", 0, 1), ("M", 1), ("M", 0)):
            body.add_gate(name, *qudits)
        body.add_gates("N1", [0, 1], prob=0.2)
        body.add_gate("DETECTOR", expr=expr)
        body = body * 5 if nested else body
        circuit = Circuit(2, q)
        circuit.add_gate("N1", 0, prob=0.7)     # so that record 0 flips in some shots
        circuit.add_gate("M", 0)
        circuit = circuit + body * 3000
        if listed:
            circuit.operations
        return circuit

    plain = text.replace("-00", "0").replace("-0", "0")
    results = []
    for circuit in (make(text), make(text, True), make(plain)):
        np.random.seed(1)
        random.seed(2)
        results.append(Program(circuit).sample_detectors(20)[0])
    # Twice record 0 is 0 at q = 2.
    assert results[0].any() == (q != 2 or text not in ("2*rec[-0]", "rec[0] + rec[-0]"))
    assert np.array_equal(results[0], results[1]) and np.array_equal(results[0], results[2])


@pytest.mark.usefixtures("streams_of_2_0")
@needs_jit
@pytest.mark.parametrize("dimension, rounds, ruled", [(2, 200, False), (2, 60_000, True), (3, 20, False), (3, 5000, True)])
def test_a_rule_is_looked_for_where_it_pays(dimension, rounds, ruled, folded, monkeypatch):
    monkeypatch.undo()
    monkeypatch.setattr("sdim._streams.EVENTS", False)
    monkeypatch.setattr(circuit_module, "_SMALL_CALLS", -1)
    monkeypatch.setattr(_folded_reference, "_MIN_OPERATIONS", 0)
    kinds = []
    run = _folded_reference.drawn_shot
    monkeypatch.setattr(_folded_reference, "drawn_shot", lambda *a: (kinds.append(run(*a)), kinds[-1])[1])
    results = []
    for listed in (False, True):
        circuit = _code(dimension, rounds)
        if listed:
            circuit.operations
        np.random.seed(3)
        random.seed(4)
        program = Program(circuit)
        results.append((program.sample_detectors(2), random.getstate(), program.stabilizer_tableau))
    assert [type(kind[2]) is _folded_reference._LateShot for kind in kinds] == [ruled]
    assert all(np.array_equal(a, b) for a, b in zip(results[0][0], results[1][0]))
    assert results[0][1] == results[1][1]
    for name in ("x_block", "z_block", "phase_vector", "destab_x_block", "destab_z_block", "destab_phase_vector"):
        assert np.array_equal(getattr(results[0][2], name), getattr(results[1][2], name))


@needs_jit
@pytest.mark.parametrize("dimension", [2, 3])
def test_rounds_that_draw_are_run_once_and_not_looked_at(dimension, monkeypatch):
    body = Circuit(2, dimension)
    body.add_gate("H", 0)
    body.add_gate("CNOT", 0, 1)
    body.add_gate("M", [0, 1])
    monkeypatch.setattr(_folded_reference._DrawnState, "canonical", None)
    draws = []
    choice = random.choice
    monkeypatch.setattr(random, "choice", lambda x: (draws.append(1), choice(x))[1])
    circuit = body * 3000
    Program(circuit).sample_detectors(1)
    assert len(draws) in (0, 3000)          # 0 where the bits come from random.getrandbits
