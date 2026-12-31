"""
One tableau shot that sdim._native runs straight from the arrays of a circuit's store, against the
compiled Python loop of TableauRunner and the gate-by-gate loop: the same outcomes, flags, results,
final tableau and state of Python's generator for every seed, at q = 2, 3, 5, 7, 65537 and 2147483629,
the same errors, and the same behaviour when the circuit changes between shots.
"""

import copy
import importlib
import itertools
import os
import pickle
import random
import subprocess
import sys
import threading
from collections import OrderedDict

import numpy as np
import pytest

from sdim import Circuit, Program
from sdim import _backend, program
from sdim.dem import _stream_key
from sdim.gatedata import GateData
from sdim.program import _open_store
from sdim.stim_io import from_stim
from sdim.tableau import tableau_runner
from tests._jit_mode import JIT, compiled_only
from tests._streams import switched

DIMENSIONS = [2, 3, 5, 7, 65537, 2147483629]
ONE = ["I", "X", "X_INV", "Z", "Z_INV", "H", "H_INV", "P", "P_INV"]
MEASURE = ["M", "M_X", "RESET"]
TWO = ["CNOT", "CNOT_INV", "CZ", "CZ_INV", "SWAP"]

pytestmark = pytest.mark.skipif(_backend._native() is None, reason="needs sdim._native")


def let_the_flat_shot_run(m):
    """The flat shot is C++ and needs no numba, and only this flag keeps it off without the JIT. Set it for the
    side that is meant to take the flat shot, so that it is not compared with its own path."""
    m.setattr(tableau_runner, "JIT_ENABLED", True)


@pytest.fixture
def flat_shot_on(monkeypatch):
    let_the_flat_shot_run(monkeypatch)


_with_flat_shot = pytest.mark.usefixtures("flat_shot_on")


def random_circuit(q, seed, n=None, length=None, *, noise=False, measure=0.3):
    rng = random.Random(seed)
    n = n or rng.randint(2, 9)
    length = length or rng.randint(20, 150)
    c = Circuit(n, q)
    records = 0
    for _ in range(length):
        r = rng.random()
        if r < measure:
            gate = rng.choice(MEASURE)
            qudits = rng.sample(range(n), rng.randint(1, n))
            c.add_gate(gate, qudits)
            records += 0 if gate == "RESET" else len(qudits)
        elif r < measure + 0.25:
            c.add_gate(rng.choice(ONE), rng.sample(range(n), rng.randint(1, n)))
        elif r < 0.9:
            if n == 1:
                continue
            a, b = rng.sample(range(n), 2)
            c.add_gate(rng.choice(TWO), a, b)
        elif r < 0.95 and records:
            terms = " + ".join(f"{rng.randint(1, 3)}*rec[-{rng.randint(1, records)}]" for _ in range(rng.randint(1, 3)))
            c.add_gate(rng.choice(["DETECTOR", "LOGICAL_OBSERVABLE"]), expr=terms)
        elif noise:
            c.add_gate("N1", rng.randrange(n), prob=0.1, noise_channel="d")
        else:
            c.add_gate("TICK")
    c.add_gate("M", list(range(n)))
    return c


def state_of(p):
    t = p.stabilizer_tableau
    arrays = (t.x_block, t.z_block, t.phase_vector, t.destab_x_block, t.destab_z_block, t.destab_phase_vector)
    return ([(a.dtype, a.shape, a.tobytes()) for a in arrays], list(t.__dict__)[:8], p.measurement_results)


def run(circuit, seed, how, call):
    """(what the call returns, the state it leaves, the generator's state), by 'flat', 'runner' or 'gates'."""
    with pytest.MonkeyPatch.context() as m:
        if how != "flat":
            m.setattr(Program, "_flat_shot", lambda self: None)
            m.setattr(tableau_runner, "_NATIVE_RUN", False)
        if how == "gates":
            m.setattr(tableau_runner.TableauRunner, "compile", classmethod(lambda cls, *a, **k: None))
        used = []
        if how == "flat":
            let_the_flat_shot_run(m)
            kept = tableau_runner.flat_shot
            m.setattr(tableau_runner, "flat_shot", lambda *a: used.append(kept(*a)) or used[-1])
        random.seed(seed)
        p = Program(circuit)
        out = p.sample_measurements(1, method="tableau") if call == "sample" else p.simulate(shots=1, force_tableau=True)
        after = random.getstate()
        if how == "flat":
            assert used and used[-1] is not None
        return out, state_of(p), after


def same(a, b):
    out_a, state_a, after_a = a
    out_b, state_b, after_b = b
    if isinstance(out_a, np.ndarray):
        assert out_a.dtype == out_b.dtype and out_a.shape == out_b.shape and out_a.tobytes() == out_b.tobytes()
        assert out_a.flags.writeable and out_a.flags.c_contiguous
    else:
        assert out_a == out_b and repr(out_a) == repr(out_b)
    assert state_a == state_b and repr(state_a[2]) == repr(state_b[2])
    assert after_a == after_b


@pytest.mark.parametrize("call", ["sample", "simulate"])
@pytest.mark.parametrize("q", DIMENSIONS)
def test_a_shot_equals_the_other_loops(q, call, state):
    for seed in range(25):
        flat = run(random_circuit(q, seed), seed, "flat", call)
        same(flat, run(random_circuit(q, seed), seed, "runner", call))
        if seed < 8:
            same(flat, run(random_circuit(q, seed), seed, "gates", call))
    # The circuits above measure so often that the sign of a phase shows in none of them. These measure little.
    for seed in range(25, 55):
        few = lambda: random_circuit(q, seed, measure=0.02)  # noqa: B023, E731
        same(run(few(), seed, "flat", call), run(few(), seed, "runner", call))


@pytest.fixture(params=[1, 1 << 30], ids=["columns", "rows"])
def state(request, monkeypatch):
    """Both states of a flat shot at q = 2, at every size."""
    monkeypatch.setattr(tableau_runner, "_COLUMN_QUDITS", request.param)
    monkeypatch.setattr(tableau_runner, "_COLUMN_QUDITS_ODD", request.param)


@pytest.mark.parametrize("q", [2, 3, 7])
def test_more_qudits_than_a_word(q, state):
    for seed, n in ((0, 63), (1, 64), (2, 65), (3, 130)):
        circuit = lambda: random_circuit(q, seed, n, 6 * n, measure=0.08)  # noqa: E731
        same(run(circuit(), seed, "flat", "sample"), run(circuit(), seed, "runner", "sample"))


def test_one_row_in_int64_equals_the_row_of_the_general_call():
    for q in (2, 3):
        for seed in range(12):
            outs = []
            for options in ({}, {"chunk_size": 1}, {"dtype": np.dtype(np.int64)}):
                p = Program(random_circuit(q, seed))
                random.seed(seed)
                row = p.sample_measurements(1, method="tableau", **options)
                outs.append((row.tobytes(), row.shape, row.dtype, row.flags.writeable, random.getstate(),
                             repr(p.measurement_results)))
            assert outs[0] == outs[1] == outs[2]


def test_a_call_with_one_row_keeps_the_locks_and_the_errors():
    circuit = Circuit(2, 2)
    circuit.add_gate("H", 0)
    circuit.add_gate("M", [0, 1])
    p = Program(circuit)
    store = _open_store(circuit)
    p.sample_measurements(1, method="tableau")
    assert store.readers == 0
    circuit.add_gate("DETECTOR", expr="rec[-7]")
    with pytest.raises(ValueError):
        p.sample_measurements(1, method="tableau")
    assert store.readers == 0
    for bad in ({"reference": "x"}, {"reference": "phase_space"}, {"chunk_size": 0}, {"bit_packed": 1, "dtype": float}):
        with pytest.raises((ValueError, TypeError)):
            Program(circuit).sample_measurements(1, method="tableau", **bad)


def test_attributes_are():
    native = _backend._native()

    class Some:
        a = None

    value = Some.a = object()
    assert native.attributes_are(()) and native.attributes_are(((Some, "a", value),))
    assert not native.attributes_are(((Some, "a", value), (Some, "a", None)))
    with pytest.raises(AttributeError):
        native.attributes_are(((Some, "b", None),))
    for bad in ([], (1,), ((Some, "a"),)):
        with pytest.raises(TypeError):
            native.attributes_are(bad)


@pytest.mark.parametrize("name", ["__copy__", "__deepcopy__", "__getstate__", "__reduce_ex__", "__reduce__",
                                  "__setstate__", "registry", None])
def test_copy_hooks_are_seen_with_and_without_the_extension(name, monkeypatch):
    import copyreg
    from sdim.tableau import tableau_prime
    if name == "registry":
        monkeypatch.setitem(copyreg.dispatch_table, tableau_prime.ExtendedTableau, lambda t: None)
    elif name is not None:
        monkeypatch.setattr(tableau_prime.ExtendedTableau, name, lambda self, *a: None, raising=False)
    with _backend._without_native():
        assert tableau_prime.plain_copies() is (name is None)
    assert tableau_prime.plain_copies() is (name is None)
    p = Program(random_circuit(2, 3))
    assert (p._flat_shot() is not None) is (name is None and JIT)


def test_the_listed_keys_are_those_of_a_default_tableau():
    from sdim.tableau.tableau_prime import ExtendedTableau
    for q in (2, 3):
        assert tuple(ExtendedTableau(2, q).__getstate__()) == tableau_runner._FRESH_KEYS
        p = Program(random_circuit(q, 3))
        p.sample_measurements(1, method="tableau")
        assert tuple(p.stabilizer_tableau.__getstate__()) == tableau_runner._FRESH_KEYS


@pytest.mark.skipif(_backend._native() is None, reason="the call is in sdim._native")
def test_a_generator_of_ones_own_does_not_take_the_single_call(monkeypatch):
    """One call checks the copies and the generator and makes the shot. Where a check says no, nothing was drawn."""
    c = random_circuit(2, 4, 6, 60)
    random.seed(5)
    row = Program(c).sample_measurements(1, method="tableau")

    class Own(random.Random):
        def choice(self, seq):
            return super().choice(seq)

    own = Own(5)
    monkeypatch.setattr(random, "choice", own.choice)
    assert np.array_equal(Program(c).sample_measurements(1, method="tableau"), row)


def test_the_generator_is_found_with_and_without_the_extension(monkeypatch):
    from sdim.tableau import _draws

    class Plain(random.Random):
        pass

    class Choice(random.Random):
        def choice(self, seq):
            return seq[0]

    class Below(random.Random):
        def _randbelow(self, n):
            return 0

    class Bits(random.Random):
        def getrandbits(self, k):
            return 0

    def found():
        bits = _draws.stock_getrandbits(_draws.measurement_outcome)
        return None if bits is None else bits.__self__

    changed = random.Random(1)
    changed.getrandbits = lambda k: 0
    generators = [(random.Random(1), True), (Plain(1), True), (Choice(1), False), (Below(1), False), (Bits(1), False),
                  (random.SystemRandom(), False), (changed, False), (object(), False)]
    for rng, stock in generators:
        with _draws.private_draws(rng):
            with _backend._without_native():
                assert found() is (rng if stock else None)
            assert found() is (rng if stock else None)
    for choice, want in ((random.Random(2).choice, True), (lambda seq: seq[0], False), (Choice(1).choice, False)):
        monkeypatch.setattr(random, "choice", choice)
        with _backend._without_native():
            assert found() is (choice.__self__ if want else None)
        assert found() is (choice.__self__ if want else None)


@_with_flat_shot
@pytest.mark.parametrize("q", DIMENSIONS)
def test_a_row_without_a_program_is_the_row_of_a_program(q):
    for case in range(12):
        make = lambda: random_circuit(q, case, case % 6 + 3)  # noqa: E731
        random.seed(case)
        want = Program(make()).sample_measurements(1, method="tableau")
        after = random.getstate()
        random.seed(case)
        got = program._sample_row(make())
        assert random.getstate() == after
        same_row = got.dtype == want.dtype and got.shape == want.shape and got.tobytes() == want.tobytes()
        assert same_row and got.flags.writeable
    noisy, t, empty = Circuit(2, q), Circuit(2, q), Circuit(2, q)
    noisy.add_gate("N1", 0, prob=0.5, noise_channel="d")
    noisy.add_gate("M", 0)
    t.add_gate("T", 0)
    t.add_gate("M", 0)
    for circuit in (noisy, t, empty):
        assert program._sample_row(circuit, 1) is None
    assert random.getstate() == after


def seeded_outcomes(seed, d):
    """The outcomes of a seeded row in plain Python: floor(x d / 2^64) of the words x of one xoshiro256++ generator."""
    full = (1 << 64) - 1
    start, gamma = _stream_key(seed)

    def mix(z):
        z = (z ^ z >> 30) * 0xBF58476D1CE4E5B9 & full
        z = (z ^ z >> 27) * 0x94D049BB133111EB & full
        return z ^ z >> 31

    def rotl(x, k):
        return (x << k | x >> 64 - k) & full

    s = [mix((start + (2 ** 62 + j + 1) * gamma) & full) for j in range(4)]
    while True:
        yield ((rotl((s[0] + s[3]) & full, 23) + s[0]) & full) * d >> 64
        t = s[1] << 17 & full
        s[2] ^= s[0]
        s[3] ^= s[1]
        s[1] ^= s[2]
        s[0] ^= s[3]
        s[2] ^= t
        s[3] = rotl(s[3], 45)


@_with_flat_shot
@pytest.mark.parametrize("q", DIMENSIONS)
def test_a_seeded_row_draws_from_its_own_generator(q):
    before = random.getstate(), np.random.get_state()[1].tobytes()
    for seed in (0, 1, 2 ** 64 - 1, 2 ** 200 + 7, np.random.SeedSequence(5)):
        for case in range(6):
            circuit = random_circuit(q, case, 6)
            native, ops = flat_ops(circuit)
            words = seeded_outcomes(seed, q)
            shot = native.BitsShot(6) if q == 2 else native.DenseShot(6, q)
            want = native.flat_shot(ops, shot, lambda bits: next(words)).row()
            assert np.array_equal(program._sample_row(circuit, seed), want)
    assert before == (random.getstate(), np.random.get_state()[1].tobytes())
    with pytest.raises((TypeError, ValueError)):
        program._sample_row(circuit, "seed")


@_with_flat_shot
def test_a_shot_reads_the_operations_that_are_kept():
    c = Circuit(3, 2)
    c.add_gate("H", [0, 1])
    c.add_gate("M", [0, 1, 2])
    p = Program(c)
    p.sample_measurements(1, method="tableau")
    derived = _open_store(c)._derived
    kept = derived["flat_operations"]
    Program(c).sample_measurements(1, method="tableau")
    assert derived["flat_operations"] is kept
    derived["flat_operations"] = "something else"
    assert p.sample_measurements(1, method="tableau").shape == (1, 3)
    assert derived["flat_operations"].measurements == 3
    c.add_gate("M", 0)
    assert p.sample_measurements(1, method="tableau").shape == (1, 4)


def test_the_gate_ids_are_those_of_the_gate_table():
    ids = {name: GateData(3).gate_id(name) if hasattr(GateData(3), "gate_id") else None for name in ONE}
    if None in ids.values():
        c = Circuit(2, 3)
        names = [*ONE, *TWO, *MEASURE]
        for name in names:
            c.add_gate(name, 0, 1) if name in TWO else c.add_gate(name, 0)
        ids = {op.name: op.gate_id for op in c.operations}
    known = {"I": 0, "X": 1, "X_INV": 2, "Z": 3, "Z_INV": 4, "H": 5, "H_INV": 6, "P": 7, "P_INV": 8, "CNOT": 9,
             "CNOT_INV": 10, "CZ": 11, "CZ_INV": 12, "SWAP": 13, "M": 14, "M_X": 15, "RESET": 16}
    assert ids == {name: known[name] for name in ids}


@_with_flat_shot
def test_what_a_flat_shot_leaves_to_the_other_paths(monkeypatch):
    monkeypatch.setattr("sdim._object_shot.tableau_shot", lambda *_: None)      # which takes noise
    def takes(circuit, **state):
        p = Program(circuit)
        p.__dict__.update(state)
        random.seed(1)
        before = random.getstate()
        taken = p._flat_shot() is not None
        assert taken or random.getstate() == before
        return taken
    plain = Circuit(2, 3)
    plain.add_gate("H", 0)
    plain.add_gate("M", [0, 1])
    assert takes(plain)
    for gate, args, params in (("N1", (0,), dict(prob=0.1, noise_channel="d")), ("MUL", (0,), dict(a=2)),
                               ("X", (-1,), {}), ("CNOT", (0, 0), {}), ("X", (5,), {})):
        c = Circuit(2, 3)
        c.add_gate("M", 0)
        try:
            c.add_gate(gate, *args, **params)
        except (ValueError, IndexError):
            continue
        assert not takes(c), gate
    noisy = Circuit(2, 3)
    noisy.add_gate("N1", 0, prob=0.1, noise_channel="d")
    noisy.add_gate("M", 0)
    assert not takes(noisy) and takes(noisy, _tableau_noise_enabled=False)
    made = copy.deepcopy(plain)
    assert made.operations and not takes(made)      # its instructions are objects now


@pytest.mark.parametrize("expr", ["rec[-3]", "rec[-1] + rec[5]", "rec[2]", "rec[-1 - 1]", "rec[ -4 ]", "rec[0] + rec[-9]"])
def test_a_bad_detector_raises_what_it_did_and_draws_nothing(expr):
    def error(flat):
        c = Circuit(2, 2)
        c.add_gate("H", 0)
        c.add_gate("M", [0, 1])
        c.add_gate("DETECTOR", expr=expr)
        with pytest.MonkeyPatch.context() as m:
            if not flat:
                m.setattr(Program, "_flat_shot", lambda self: None)
            random.seed(5)
            before = random.getstate()
            try:
                Program(c).sample_measurements(1, method="tableau")
            except Exception as e:
                assert random.getstate() == before
                return type(e), str(e)
    assert error(True) == error(False) is not None


def test_texts_of_every_spelling_need_the_records_they_did():
    pieces = ["rec[-1]", "rec[ -2 ]", "rec[0]", "rec[2]", "rec[02]", "rec[-0]", "2*rec[-3]", "rec[-03]", "rec[+1]", "12", "-", "+", "(rec[-2])", "3 * rec[-1]"]
    for size, text in ((k, " + ".join(t)) for k in (1, 2, 3) for t in itertools.product(pieces, repeat=k)):
        needed = program._records_needed(text)
        for records in range(4):
            c = Circuit(4, 5)
            c.add_gate("H", 0)
            if records:
                c.add_gate("M", list(range(records)))
            c.add_gate("DETECTOR", expr=text)
            made = tableau_runner.flat_operations(_open_store(c), 4, 5, program._records_needed_cached)
            assert (made is not None) == (needed is not None and needed <= records), (text, records, needed)
        if size == 3 and random.Random(text).random() > 0.2:
            continue


def test_a_circuit_that_changes_after_a_shot(state):
    for q in (2, 5):
        c, twin = Circuit(3, q), Circuit(3, q)
        for x in (c, twin):
            x.add_gate("H", 0)
            x.add_gate("CNOT", 0, 1)
            x.add_gate("M", [0, 1, 2])
            x.add_gate("DETECTOR", expr="rec[-1]")
        p = Program(c)
        random.seed(3)
        first = p.sample_measurements(1, method="tableau")
        # The shot's tableau and results are those of the circuit it ran, whatever is appended before they are read.
        c.add_gate("X", [0, 1, 2])
        c.add_gate("M", [0, 1, 2])
        same((first, state_of(p), 0), (*run(twin, 3, "runner", "sample")[:2], 0))
        longer = copy.deepcopy(c)
        for seed in range(4):
            random.seed(seed)
            out = p.sample_measurements(1, method="tableau")
            same((out, state_of(p), 0), (*run(longer, seed, "runner", "sample")[:2], 0))


def test_a_changed_detector_is_checked_again():
    c = Circuit(2, 2)
    c.add_gate("M", [0, 1])
    c.add_gate("DETECTOR", expr="rec[-1]")
    p = Program(c)
    p.sample_measurements(1, method="tableau")
    params = _open_store(c).blocks[1][4]
    p.sample_measurements(1, method="tableau")
    params["expr"] = "rec[-7]"
    with pytest.raises(ValueError):
        p.sample_measurements(1, method="tableau")


def test_loops_are_written_out_for_a_shot():
    from sdim.stim_io import from_stim
    text = "H 0\nREPEAT 5 {\nCX 0 1\nM 1\nR 1\nDETECTOR rec[-1]\n}\nM 0"
    folded, flat = from_stim(text), from_stim(text)
    assert flat.operations
    random.seed(2)
    a = Program(folded).sample_measurements(1, method="tableau")
    random.seed(2)
    b = Program(flat).sample_measurements(1, method="tableau")
    assert a.tolist() == b.tolist()


def test_the_returned_array_and_results_are_the_callers_own(state):
    c = Circuit(2, 3)
    c.add_gate("M", [0, 1])
    p = Program(c)
    out = p.sample_measurements(1, method="tableau")
    out[:] = 2
    assert [[r[0].measurement_value for r in per] for per in p.measurement_results] == [[0], [0]]
    flat = p.simulate(shots=1)
    kept = p.measurement_results[0][0][0]
    flat.clear()
    assert p.measurement_results[0][0][0] is kept
    assert copy.deepcopy(p).measurement_results == p.measurement_results


def flat_ops(circuit):
    native = _backend._native()
    return native, native.flat_ops(_open_store(circuit), circuit.num_qudits, circuit.dimension, program._records_needed_cached)


def arrays_of(shot, n):
    out = [np.empty((n, n) if k % 3 < 2 else n, dtype=np.int64) for k in range(6)]
    shot.store(*out)
    return out


@pytest.mark.parametrize("sizes, seeds", [((1, 2, 3, 5, 9), 80), ((30, 63, 64), 60), ((65, 100, 127, 128, 129), 80), ((200, 511, 513, 700), 12), ((1500,), 2)])
def test_columns_give_the_records_of_the_rows_on_every_instruction_set(sizes, seeds):
    for seed in range(seeds):
        rng = random.Random(seed)
        n = rng.choice(sizes)
        c = random_circuit(2, seed, n, rng.choice([20, 3 * n, 8 * n]), measure=rng.choice([0.01, 0.05, 0.3]))
        native, ops = flat_ops(c)
        rows = native.BitsShot(n)
        random.seed(seed)
        want = native.flat_shot(ops, rows, random.getrandbits)
        after = random.getstate()
        for isa in native.supported_isas():
            random.seed(seed)
            got = native.flat_column_shot(ops, random.getrandbits, isa)
            assert random.getstate() == after
            for a, b in zip(want.arrays(), got.arrays()):
                assert a.dtype == b.dtype and a.tolist() == b.tolist(), (seed, isa)
        replayed = native.BitsShot(n)
        native.flat_replay(got, replayed)
        assert all(a.tobytes() == b.tobytes() for a, b in zip(arrays_of(rows, n), arrays_of(replayed, n)))


@pytest.mark.parametrize("layers, reach", [(3, 1), (6, 4), (8, 5000)])
def test_columns_with_lists_of_the_strings_at_each_qubit_give_the_records_of_the_rows(layers, reach):
    """
    From 4,096 qubits on a pass finds its strings from lists. The three circuits have only strings in the lists,
    some that left them, and so many that left them that the shot gives the lists up.
    """
    n = 5000
    rng = random.Random(layers)
    c = Circuit(n, 2)
    for _ in range(layers):
        for gate in ("H", "P", "X"):
            c.add_gate(gate, rng.sample(range(n), n // 2))
        order = list(range(n))
        for at in range(0, n, reach):
            order[at:at + reach] = rng.sample(order[at:at + reach], len(order[at:at + reach]))
        shift = rng.randrange(2)
        for k in range(shift, n - 1, 2):
            c.add_gate(rng.choice(["CNOT", "CZ", "SWAP"]), order[k], order[k + 1])
        for gate in ("M", "M_X", "RESET"):
            c.add_gate(gate, rng.sample(range(n), n // 40))
    c.add_gate("M", list(range(n)))
    native, ops = flat_ops(c)
    random.seed(7)
    want = native.flat_shot(ops, native.BitsShot(n), random.getrandbits)
    after = random.getstate()
    for isa in native.supported_isas():
        random.seed(7)
        got = native.flat_column_shot(ops, random.getrandbits, isa)
        assert random.getstate() == after
        for a, b in zip(want.arrays(), got.arrays()):
            assert (a == b).all(), isa


@pytest.mark.parametrize("q", [3, 5, 32749, 32771, 65537, 2147483629])
def test_residues_give_the_records_of_the_dense_shot_on_every_instruction_set(q):
    for seed in range(60):
        rng = random.Random(seed)
        n = rng.choice([1, 2, 3, 8, 15, 16, 17, 33, 65]) if seed else 513
        c = random_circuit(q, seed, n, rng.choice([20, 3 * n, 8 * n]) if seed else 2 * n, measure=rng.choice([0.02, 0.3])
                           ) if n > 1 else Circuit(1, q)
        if n == 1:
            for gate in ("H", "P", "M", "H_INV", "Z", "M_X", "P", "M", "RESET", "X", "M"):
                c.add_gate(gate, 0)
        native, ops = flat_ops(c)
        dense = native.DenseShot(n, q)
        random.seed(seed)
        want = native.flat_shot(ops, dense, random.getrandbits)
        after = random.getstate()
        for isa in native.supported_isas():
            random.seed(seed)
            got = native.flat_column_shot(ops, random.getrandbits, isa)
            assert random.getstate() == after
            for a, b in zip(want.arrays(), got.arrays()):
                assert a.dtype == b.dtype and a.tolist() == b.tolist(), (seed, isa)
        if n <= 65:
            replayed = native.DenseShot(n, q)
            native.flat_replay(got, replayed)
            assert all(a.tobytes() == b.tobytes() for a, b in zip(arrays_of(dense, n), arrays_of(replayed, n)))


@pytest.mark.parametrize("q", [3, 65537])
def test_more_qudits_than_the_dense_loop_takes(q):
    def ghz():
        c = Circuit(1100, q)
        c.add_gate("H", 1090)
        for k in (3, 700, 1099):
            c.add_gate("CNOT", 1090, k)
        c.add_gate("M", [3, 700, 5, 1090, 1099])
        return c
    same(run(ghz(), 4, "flat", "sample"), run(ghz(), 4, "runner", "sample"))


def test_a_replay_refuses_the_records_of_another_shot():
    c = Circuit(2, 2)
    c.add_gate("X", 0)
    c.add_gate("M", [0, 1, 0])
    native, ops = flat_ops(c)
    records = native.flat_column_shot(ops, lambda k: 1)
    with pytest.raises(ValueError):
        native.flat_replay(records, native.BitsShot(3))
    started = native.BitsShot(2)
    native.flat_replay(records, started)
    with pytest.raises(RuntimeError):
        native.flat_replay(records, started)        # from |1> the outcome is 0
    c.add_gate("H", 0)
    c.add_gate("M", 0)
    ops = flat_ops(c)[1]
    for error in (KeyError, MemoryError):
        def broken(k):
            raise error
        with pytest.raises(error):
            native.flat_column_shot(ops, broken)


def noisy_circuit(q, seed, n, length):
    """A random circuit whose gate loop is worth a native reference shot, with noise and detectors."""
    c = random_circuit(q, seed, n, length, noise=True, measure=0.15)
    for k in range(1, n + 1):
        c.add_gate("DETECTOR", expr=f"rec[-{k}]")
    return c


def sampled(circuit, seed, calls, detectors):
    """The arrays of repeated frame sampler calls, and after each what the program and the generator hold."""
    random.seed(seed)
    p = Program(circuit)
    out = []
    for k in range(calls):
        sample = p.sample_detectors if detectors and k % 2 else p.sample_measurements
        np.random.seed(seed + k)
        got = sample(5)
        got = got if isinstance(got, tuple) else (got,)
        out.append(([(a.dtype, a.shape, a.tobytes()) for a in got if isinstance(a, np.ndarray)], random.getstate()))
        if k == calls - 1 or k == 1 and seed % 2:
            out.append(state_of(p))
    return out


@pytest.mark.usefixtures("streams_of_2_0")
@pytest.mark.parametrize("q", DIMENSIONS)
def test_the_frame_samplers_reference_shot_is_the_same_on_every_path(q, monkeypatch):
    replays = []
    kept = tableau_runner.flat_reference
    monkeypatch.setattr(tableau_runner, "flat_reference", lambda *a: replays.append(kept(*a)) or replays[-1])
    fused = []
    shot = tableau_runner.flat_shot
    monkeypatch.setattr(tableau_runner, "flat_shot", lambda *a: fused.append(shot(*a)) or fused[-1])
    for seed in range(8):
        n = (3, 5, 20, 70)[seed % 4]
        circuit = lambda: noisy_circuit(q, seed, n, 12 * n + 60)  # noqa: B023, E731
        with monkeypatch.context() as m:
            let_the_flat_shot_run(m)
            new = sampled(circuit(), seed, 4, seed >= 4)
        with monkeypatch.context() as m:
            m.setattr(tableau_runner, "columns_run", lambda n, d: False)
            m.setattr(program, "_REPLAY_REFERENCE", False)
            old = sampled(circuit(), seed, 4, seed >= 4)
        assert len(new) == len(old)
        for a, b in zip(new, old):
            assert a == b and repr(a) == repr(b), (seed, n)
    assert any(r is not None for r in fused) and any(r is not None for r in replays)


@pytest.mark.usefixtures("streams_of_2_0")
@pytest.mark.parametrize("fits", [True, False])
def test_the_model_of_the_reference_shot_takes_over_at_two(fits, monkeypatch):
    """Replays until they cost about a model, then the model, or replays for good where none can be made."""
    models, replays = [], []
    kept, shot = program._affine_reference, tableau_runner.flat_reference
    monkeypatch.setattr(program, "_affine_reference", lambda *a: models.append(kept(*a) if fits else False) or models[-1])
    monkeypatch.setattr(tableau_runner, "flat_reference", lambda *a: replays.append(shot(*a)) or replays[-1])
    calls = 60
    with monkeypatch.context() as m:
        let_the_flat_shot_run(m)
        new = sampled(noisy_circuit(2, 1, 60, 300), 1, calls, False)
    if JIT:     # no model otherwise, the rows are compared all the same
        assert len(models) == 1 and bool(models[0]) == fits
        assert 2 <= len(replays) <= 40 if fits else len(replays) >= calls - 2
    else:
        assert any(r is not None for r in replays)
    with monkeypatch.context() as m:
        m.setattr(program, "_REPLAY_REFERENCE", False)
        old = sampled(noisy_circuit(2, 1, 60, 300), 1, calls, False)
    assert new == old


@compiled_only("the affine reference model")
def test_a_new_process_never_loads_numba_for_the_model():
    code = switched(False) + """
import sys, sdim
from sdim import Circuit, Program
n = 200
c = Circuit(n, 2)
for _ in range(4):
    c.add_gate("H", list(range(n)))
    c.add_gate("CNOT", list(range(0, n, 2)), list(range(1, n, 2)))
    c.add_gate("N1", list(range(n)), prob=0.01, noise_channel="d")
    c.add_gate("M", list(range(n)))
p = Program(c)
for _ in range(200):
    p.sample_measurements(1)
print("numba" in sys.modules, p._frame_cache.replays, bool(p._frame_cache.affine))
"""
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout.split()
    assert out[0] == "False" and 2 <= int(out[1]) <= 60 and out[2] == "True"


def test_when_the_model_is_due():
    """The rule reads counts only. At q = 2 it never says yes on a small circuit, and else after a few calls."""
    class Counts:
        def __init__(self, n, d, operations, records, draws, replays):
            self.size, self.draws, self.replays = (n, d), draws, replays
            self.plan = type("Plan", (), {"op": np.zeros(operations), "num_records": records})

    def calls(*counts):
        return next(k for k in range(10 ** 6) if program._model_is_due(Counts(*counts, k)))

    assert not program._model_is_due(Counts(26, 2, 188, 74, 8, 10 ** 9))
    # A wide circuit with few operations, whose shot costs what clearing its strings costs.
    assert calls(3000, 2, 11, 1, 1) <= 5
    found = [calls(n, 2, *rest) for n, *rest in ((241, 9500, 1500, 120), (1000, 21000, 1000, 1000),
                                                 (2014, 24604, 8642, 960))]
    assert all(1 <= k <= 30 for k in found), found


def same_records_on_every_instruction_set(circuit, seed):
    """Compares flat_column_shot with the shot that keeps the whole tableau."""
    n, q = circuit.num_qudits, circuit.dimension
    native, ops = flat_ops(circuit)
    random.seed(seed)
    want = native.flat_shot(ops, native.BitsShot(n) if q == 2 else native.DenseShot(n, q), random.getrandbits)
    after = random.getstate()
    for isa, pext in itertools.product(native.supported_isas(), (True, False)):
        random.seed(seed)
        got = native.flat_column_shot(ops, random.getrandbits, isa, pext)
        assert random.getstate() == after
        for a, b in zip(want.arrays(), got.arrays()):
            assert (a == b).all(), (seed, isa)


def test_a_circuit_that_needs_the_phase_of_a_later_pivot():
    """The smallest circuit found with a wrong record when a batch drops column_shot.cpp's missing_sign."""
    c = Circuit(2, 2)
    for gate, *qubits in (("H", 0), ("CNOT", 0, 1), ("M", 1), ("H", 1), ("H", 0), ("M", 1), ("P", 0), ("CZ", 0, 1),
                          ("P", 0), ("H", 0), ("M", 0)):
        c.add_gate(gate, *qubits)
    for seed in range(16):
        same_records_on_every_instruction_set(c, seed)


@pytest.mark.parametrize("q", [2, 3, 65537])
@pytest.mark.parametrize("pairs", [1, 2, 63, 64, 65])
def test_the_same_pivot_many_times_in_a_batch(q, pairs):
    """Measure, H and measure again on one qudit, so that collapses that wait together use one pivot."""
    for seed in range(4):
        for n in (1, 3, 70):
            c = Circuit(n, q)
            for a in range(n):
                c.add_gate("H", a)
                if a:
                    c.add_gate("CNOT" if a % 2 else "CZ", a - 1, a)
                c.add_gate("P", a)
            for _ in range(pairs):
                c.add_gate("M", seed % n)
                c.add_gate("H", seed % n)
                c.add_gate("M", seed % n)
                c.add_gate("P", seed % n)
                c.add_gate("H", seed % n)
            c.add_gate("M", list(range(n)))
            same_records_on_every_instruction_set(c, seed)


@pytest.mark.parametrize("n", [1100, 2100])
@pytest.mark.parametrize("q", [3, 257, 2147483629])
def test_random_circuits_on_more_than_1024_qudits(q, n):
    rng = random.Random(q + n)
    c = Circuit(n, q)
    near = [rng.randrange(n) for _ in range(40)]        # they meet often, and lie in many blocks of the state
    for _ in range(500):
        if rng.random() < 0.45:
            c.add_gate(rng.choice(ONE), rng.choice(near))
        elif rng.random() < 0.75:
            c.add_gate(rng.choice(TWO), *rng.sample(sorted(set(near)), 2))
        else:
            c.add_gate(rng.choice(MEASURE), rng.choice(near))
    c.add_gate("M", sorted(set(near)))
    same_records_on_every_instruction_set(c, 5)


@pytest.mark.parametrize("change", ["circuit", "seed", "options"])
@pytest.mark.parametrize("call", ["sample", "simulate"])
@pytest.mark.parametrize("q", [2, 3, 65537])
def test_what_changes_between_a_shot_and_the_read_of_its_results(q, call, change, state):
    """measurement_results and stabilizer_tableau are made when they are read, and are those of the shot that ran."""
    def shot():
        c = random_circuit(q, 11, 6, 80, noise=True)
        p = Program(c)
        random.seed(8)
        p._tableau_noise_enabled = False
        p.sample_measurements(1, method="tableau") if call == "sample" else p.simulate(shots=1)
        return c, p

    want = state_of(shot()[1])
    c, p = shot()
    assert "_lazy_tableau" in p.__dict__ or not JIT     # without the JIT the results are made at once
    if change == "circuit":
        c.add_gate("H", 0)
        c.add_gate("M", [0, 1])
        c.operations[0].gate_name = "X"
        c.operations.pop(3)
    elif change == "seed":
        random.seed(12345)
    else:
        p._tableau_noise_enabled = True
        p.initial_tableau = None
    before = random.getstate()
    got = state_of(p)
    assert got == want and repr(got[2]) == repr(want[2])
    assert random.getstate() == before


@_with_flat_shot
@pytest.mark.parametrize("q", [2, 3])
def test_the_shot_runs_on_the_instruction_set_that_is_set(q, monkeypatch):
    """SDIM_NATIVE_ISA, read once by native_isa, also chooses the kernel of a plain shot and of a reference shot."""
    native = _backend._native()
    asked = []

    class Spy:
        def __getattr__(self, name):
            return getattr(native, name)

        def flat_column_shot(self, ops, getrandbits, isa=""):
            asked.append(isa)
            return native.flat_column_shot(ops, getrandbits, isa)

        def flat_store_shot(self, *args):
            asked.append(args[-1])
            return native.flat_store_shot(*args)

    monkeypatch.setattr(_backend, "native_isa", lambda: "scalar")
    monkeypatch.setattr(tableau_runner, "columns_run", lambda n, d: True)
    monkeypatch.setattr(tableau_runner._backend, "_native", lambda spy=Spy(): spy)
    c = random_circuit(q, 4, 6, 60)
    Program(c).sample_measurements(1, method="tableau")
    assert tableau_runner.flat_reference(_open_store(c), 6, q, None) is not None
    assert asked == ["scalar", "scalar"]


@pytest.mark.parametrize("text", ["rec[-1] - rec[-2]", "(rec[-1]) - 2 * rec[-2]"])
def test_operations_are_kept_while_detector_dicts_hold_the_same_texts(text):
    """The dict of a detector may be edited: the kept operations stay until its text is another one."""
    c = Circuit(3, 3)
    c.add_gate("H", 0)
    c.add_gate("M", [0, 1])
    c.add_gate("DETECTOR", expr=text)
    store = _open_store(c)
    store._packed()
    params = store._params(2)
    asked = []

    def needed(expr):
        asked.append(expr)
        return 3 if "3" in expr else 2

    assert params == {"expr": text} and any(p is params for p in store.params)
    first = tableau_runner.flat_operations(store, 3, 3, needed)
    checks = len(asked)
    assert first is not None and tableau_runner.flat_operations(store, 3, 3, needed) is first
    params["note"] = 1
    assert tableau_runner.flat_operations(store, 3, 3, needed) is first and len(asked) == checks
    params["expr"] = "rec[-1] + 0 * (rec[-2])"
    second = tableau_runner.flat_operations(store, 3, 3, needed)
    assert second is not None and second is not first and asked[-1] == params["expr"]
    params["expr"] = "rec[-3]"
    assert tableau_runner.flat_operations(store, 3, 3, needed) is None
    params["expr"] = 5
    assert tableau_runner.flat_operations(store, 3, 3, needed) is None
    del params["expr"]
    assert tableau_runner.flat_operations(store, 3, 3, needed) is None


def looped(q, seed, *, noise=False):
    """The text of a circuit with nested loops, and a detector in each round."""
    rng = random.Random(seed)
    n = rng.randint(3, 7)

    def body():
        lines = []
        for _ in range(rng.randint(1, 6)):
            a, b = rng.sample(range(n), 2)
            lines += [rng.choice([f"H {a}", f"CNOT {a} {b}", f"CZ {a} {b}", f"R {a}", f"MX {a}", f"M {a}"])]
        if noise:
            lines.append(f"X_ERROR(0.2) {rng.randrange(n)}")
        a = rng.randrange(n)
        return lines + [f"M {a} {(a + 1) % n}", "DETECTOR rec[-1] rec[-2]"]

    lines = body() + ["REPEAT %d {" % rng.randint(1, 5), *body(), "REPEAT %d {" % rng.randint(1, 4), *body(), "}", *body(), "}"]
    return "\n".join(lines + body() + ["M " + " ".join(map(str, range(n)))])


@pytest.mark.parametrize("q", [2, 3, 5])
def test_a_circuit_with_loops_runs_from_the_arrays(q, monkeypatch):
    monkeypatch.setattr("sdim._object_shot.tableau_shot", lambda *_: None)      # which takes loops first
    for seed in range(15):
        text = looped(q, seed)
        got = run(from_stim(text, q), seed, "flat", "sample")
        same(got, run(from_stim(text, q), seed, "runner", "sample"))
        circuit = from_stim(text, q)
        assert _open_store(circuit).folded
        with pytest.MonkeyPatch.context() as m:
            let_the_flat_shot_run(m)
            random.seed(seed)
            row = program._sample_row(circuit)
        assert row.dtype == got[0].dtype and row.shape == got[0].shape and row.tobytes() == got[0].tobytes()
        noisy = looped(q, seed, noise=True)
        states = []
        for native in (True, False):
            with pytest.MonkeyPatch.context() as m:
                m.setattr(tableau_runner, "_NATIVE_RUN", native)
                random.seed(seed)
                np.random.seed(seed)
                p = Program(from_stim(noisy, q))
                states.append((p.sample_measurements(1, method="tableau").tolist(), state_of(p), random.getstate()))
        assert states[0] == states[1]


def test_a_loop_that_cannot_be_written_out_raises_as_before():
    messages = []
    for native in (True, False):
        with pytest.MonkeyPatch.context() as m:
            m.setattr(tableau_runner, "_NATIVE_RUN", native)
            circuit = Circuit(1, 2)
            circuit.add_gate("H", 0)
            store = _open_store(circuit)
            store._open_loop(10 ** 15)
            circuit.add_gate("M", 0)
            store._close_loop()
            with pytest.raises(OverflowError) as error:
                Program(circuit).sample_measurements(1, method="tableau")
            messages.append(str(error.value))
    assert messages[0] == messages[1]
    assert program._sample_row(circuit) is None


class OneCall:
    """sdim._native, which writes down whether program_state and program_shot did the work. With `off` they never do."""
    def __init__(self, off=False):
        self.off, self.did, self.native = off, [], _backend._native()

    def __getattr__(self, name):
        return getattr(self.native, name)

    def _ask(self, name, *args):
        out = None if self.off else getattr(self.native, name)(*args)
        self.did.append(out is not None)
        return out

    def program_state(self, *args):
        return self._ask("program_state", *args)

    def program_shot(self, *args):
        return self._ask("program_shot", *args)


def one_call(monkeypatch, off=False):
    spy = OneCall(off)
    monkeypatch.setattr(_backend, "_native", lambda: spy)
    return spy


def what_is_left(p):
    kept = {k: v if v is None or type(v) in (bool, int) else type(v) for k, v in p.__dict__.items()}
    return kept, str(p.measurement_results), {k: np.asarray(v).tolist() for k, v in p.stabilizer_tableau.__getstate__().items()}


@pytest.mark.parametrize("q, n, noise", [(2, 1, False), (2, 5, False), (2, 64, False), (2, 65, False), (2, 130, False), (2, 192, False),
                                         (2, 193, False), (3, 5, False), (3, 60, False), (6, 4, False), (2, 5, True), (3, 5, True)])
@pytest.mark.parametrize("simulate", [False, True])
@_with_flat_shot
def test_the_one_call_leaves_what_the_steps_leave(q, n, noise, simulate, monkeypatch):
    for seed in range(4):
        c = random_circuit(q, seed, n, 60, noise=noise)
        seen = []
        for off in (False, True):
            with monkeypatch.context() as m:
                spy = one_call(m, off)
                random.seed(seed), np.random.seed(seed)
                p = Program(c)
                new = {k: type(v) for k, v in p.__dict__.items()}
                rows = [str(p.simulate(1)) if simulate else p.sample_measurements(1, method="tableau").tolist() for _ in range(3)]
                if q == 2 and not off and not simulate:
                    assert spy.did == ([True] * 4 if not noise else [True] + [False] * 3)
                seen.append((new, rows, what_is_left(p), random.getstate()))
        assert seen[0] == seen[1]


@_with_flat_shot
def test_the_one_call_stops_where_something_was_replaced(monkeypatch):
    c = random_circuit(2, 3, 6, 50)
    random.seed(9)
    row = Program(c).sample_measurements(1, method="tableau")

    class Draws(random.Random):
        def getrandbits(self, k):
            return super().getrandbits(k)

    known = program._ONE_CALL[6]
    changed = [(owner, name) for owner, name, _ in known]
    for owner, name in changed:
        with monkeypatch.context() as m:
            now = owner.__dict__[name]
            if now is True:
                m.setattr(owner, name, 1)
            elif isinstance(now, property):
                m.setattr(owner, name, property(now.fget, now.fset, now.fdel))
            else:
                m.setattr(owner, name, lambda *args, _now=now, **more: _now(*args, **more))
            spy = one_call(m)
            random.seed(9)
            assert np.array_equal(Program(c).sample_measurements(1, method="tableau"), row), name
            assert spy.did == [True, False], name
    with monkeypatch.context() as m:
        m.setattr(random, "choice", Draws(9).choice)
        spy = one_call(m)
        assert np.array_equal(Program(c).sample_measurements(1, method="tableau"), row)
        assert spy.did == [True, False]
    from sdim.tableau.tableau_prime import ExtendedTableau
    with monkeypatch.context() as m:
        m.setattr(ExtendedTableau, "__setstate__", lambda self, state: self.__dict__.update(state), raising=False)
        spy = one_call(m)
        random.seed(9)
        assert np.array_equal(Program(c).sample_measurements(1, method="tableau"), row)
        assert spy.did == [True, False]


@_with_flat_shot
def test_a_text_with_loops_takes_the_one_call(monkeypatch):
    looped, rows = "H 0\nREPEAT 5 {\nM 0 1\nH 0\n}\nM 0", []
    for off in (False, True):
        with monkeypatch.context() as m:
            spy = one_call(m, off)
            random.seed(3)
            p = Program(from_stim(looped))
            rows.append([p.sample_measurements(1, method="tableau").tolist(), str(p.measurement_results), str(p.stabilizer_tableau)])
            assert any(spy.did) is not off
    assert rows[0] == rows[1]


@_with_flat_shot
def test_other_circuits_and_programs_do_not_take_the_one_call(monkeypatch):
    class Own(Program):
        pass

    listed = random_circuit(2, 5, 4, 30)
    listed.operations.append(listed.operations[0])
    two = Program(random_circuit(2, 5, 4, 30))
    two.append_circuit(random_circuit(2, 6, 4, 30))
    for make in (lambda: Program(listed), lambda: copy.copy(two), lambda: Own(listed),
                 lambda: Own(random_circuit(2, 5, 4, 30))):
        rows = []
        for off in (False, True):
            with monkeypatch.context() as m:
                spy = one_call(m, off)
                random.seed(3)
                p = make()
                rows.append([p.sample_measurements(1, method="tableau").tolist(), str(p.simulate(1))])
                assert not any(spy.did)
        assert rows[0] == rows[1]
    magic = Circuit(2, 2)
    magic.add_gate("T", 0)
    with pytest.raises(ValueError, match="T"):
        Program(magic)
    empty = Circuit(3, 2)
    assert Program(empty).sample_measurements(1, method="tableau").shape == (1, 0)


@_with_flat_shot
def test_a_text_takes_the_one_call_from_the_first_shot(monkeypatch):
    for text in ("H 0\nREPEAT 5 {\nM 0 1\nH 0\n}\nM 0", "Y 0\nH 0\nCX 0 1\nM 0 1", "H 0\nMR 0\nMX 1"):
        rows = []
        for off in (False, True):
            with monkeypatch.context() as m:
                spy = one_call(m, off)
                random.seed(3)
                p = Program(from_stim(text))
                rows.append([p.sample_measurements(1, method="tableau").tolist() for _ in range(3)] + [str(p.measurement_results), random.getstate()])
                assert off or spy.did[-3:] == [True] * 3
        assert rows[0] == rows[1]


@_with_flat_shot
def test_programs_that_the_one_call_leaves_alone(monkeypatch):
    c = random_circuit(2, 5, 4, 30)
    noisy = random_circuit(2, 5, 4, 30)
    noisy.add_gate("N1", 1, prob=0.5, noise_channel="d")
    noisy.add_gate("M", 1)
    late = random_circuit(2, 5, 4, 2_100)           # the noise is behind the rows that are looked at first
    late.add_gate("N1", 1, prob=0.5, noise_channel="d")
    late.add_gate("M", 1)

    def other_dict():
        p = Program(c)
        p.__dict__ = OrderedDict(p.__dict__)        # not an exact dict
        return p

    for make in (other_dict, lambda: Program(late), lambda: Program(noisy)):
        rows = []
        for off in (False, True):
            with monkeypatch.context() as m:
                spy = one_call(m, off)
                random.seed(3)
                p = make()
                rows.append([p.sample_measurements(1, method="tableau").tolist() for _ in range(3)] + [random.getstate()])
                assert off or spy.did == [True, False, False, False]
        assert rows[0] == rows[1]
    # The circuit read for a noiseless shot before, whose arrays then tell of the noise.
    p, q = Program(noisy), Program(noisy)
    p._tableau_noise_enabled = False
    p.sample_measurements(1, method="tableau")
    random.seed(3)
    assert [q.sample_measurements(1, method="tableau").tolist() for _ in range(3)] == rows[0][:3]


def test_the_first_row_of_a_process_is_a_usual_array():
    code = """
import pickle, numpy as np
from sdim import Circuit, Program
c = Circuit(2, 2)
c.add_gate("X", 1)
c.add_gate("M", [0, 1])
rows = [Program(c).sample_measurements(1, method="tableau") for _ in range(3)]
rows.append(np.array([[0, 1]], np.int64))
for row in rows:
    print(type(row), row.tolist(), row.dtype is np.dtype("int64"), row.flags.num, row.base, row.strides, pickle.dumps(row))
rows[0][0, 0] = 5
assert rows[1][0, 0] == 0
"""
    lines = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout.splitlines()
    assert len(lines) == 4 and len(set(lines)) == 1


@_with_flat_shot
def test_edits_copies_and_pickles_around_the_one_call(monkeypatch):
    spy = one_call(monkeypatch)
    c = Circuit(3, 2)
    c.add_gate("X", 0)
    c.add_gate("M", [0, 1])
    p = Program(c)
    others = [copy.copy(p), copy.deepcopy(p), pickle.loads(pickle.dumps(p))]
    assert p.sample_measurements(1, method="tableau").tolist() == [[1, 0]]
    first, tableau = p.measurement_results, p.stabilizer_tableau
    c.add_gate("X", 2)
    c.add_gate("M", 2)
    assert p.sample_measurements(1, method="tableau").tolist() == [[1, 0, 1]]
    assert Program(c).sample_measurements(1, method="tableau").tolist() == [[1, 0, 1]]
    assert str(first) != str(p.measurement_results) and tableau is not p.stabilizer_tableau
    assert [other.sample_measurements(1, method="tableau").tolist() for other in others] == [[[1, 0, 1]], [[1, 0]], [[1, 0]]]
    for other in (copy.copy(p), copy.deepcopy(p), pickle.loads(pickle.dumps(p))):
        assert str(other.measurement_results) == str(p.measurement_results)
        assert other.sample_measurements(1, method="tableau").tolist() == [[1, 0, 1]]
    a, b = Program(c), Program(c)
    assert a.circuits is not b.circuits and a.measurement_results is not b.measurement_results
    # Without copies, which share the arrays of the circuit, each of them is one call.
    c, spy.did[:] = Circuit(2, 2), []
    c.add_gate("M", 0)
    p = Program(c)
    assert p.sample_measurements(1, method="tableau").tolist() == [[0]]
    c.add_gate("X", 0)
    c.add_gate("M", [0, 1])
    assert p.sample_measurements(1, method="tableau").tolist() == [[0, 1, 0]]
    assert spy.did == [True] * 3


@_with_flat_shot
def test_a_shot_waits_for_who_holds_the_store():
    """An edit of several steps holds the lock of the store, and a shot of another thread comes before or after all of them."""
    c = Circuit(1, 2)
    c.add_gate("X", 0)
    c.add_gate("M", 0)
    p, store, rows = Program(c), _open_store(c), []
    other = threading.Thread(target=lambda: rows.append(p.sample_measurements(1, method="tableau").tolist()))

    def edit():
        other.start()
        other.join(0.2)
        assert not rows
        c.add_gate("M", 0)

    store.held(edit)
    other.join()
    assert rows == [[[1, 1]]]


@pytest.mark.parametrize("name, value, result", [("SDIM_NATIVE_ISA", "nothing", "ValueError"), ("SDIM_NATIVE_ISA", " Scalar ", "scalar"),
                                                 ("SDIM_NATIVE_ISA", "", "best"), ("SDIM_NO_NATIVE", "1", "off"),
                                                 ("SDIM_NO_NATIVE", "0", "best")])
def test_the_variables_are_read_when_the_one_call_is_first(name, value, result):
    """Also when they are set after the import and before the first shot."""
    code = f"""
import os, random
from sdim import Circuit, Program, _backend
c = Circuit(2, 2)
c.add_gate("H", 0)
c.add_gate("M", [0, 1])
os.environ[{name!r}] = {value!r}
random.seed(1)
try:
    Program(c).sample_measurements(1, method="tableau")
    native = _backend._native()
    print("off" if native is None else "best" if _backend.native_isa() == native.best_isa() else _backend.native_isa())
except ValueError as error:
    print("ValueError")
"""
    env = {k: v for k, v in os.environ.items() if k not in ("SDIM_NATIVE_ISA", "SDIM_NO_NATIVE")}
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env)
    assert done.stdout.split() == [result], done.stderr
