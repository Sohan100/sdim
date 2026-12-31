"""One tableau shot at composite q while sdim._streams.COMPOSITE is set, by every way to run it: a seed has one shot."""
import contextlib
import inspect
import pathlib
import random
import sys

import numpy as np
import pytest

import sdim
from sdim import Circuit, Program, _backend
from sdim._primes import isprime
from sdim.tableau import _draws
from tests._stop_lines import keeps_a_lock

NATIVE = [False] + [True] * _backend.native_available()
BLOCKS = "z_block", "x_block", "phase_vector"


@pytest.fixture(autouse=True)
def switched_on(monkeypatch):
    monkeypatch.setattr("sdim._streams.COMPOSITE", True)


def random_circuit(q, n, gates, rng):
    c = Circuit(n, q)
    for _ in range(gates):
        g, a = rng.choice(["H", "P", "X", "MUL", "CNOT", "CNOT", "SWAP", "M", "M_X", "RESET", "RESET", "N1", "N1", "N2", "TICK", "DECISION"]), rng.randrange(n)
        if g in ("CNOT", "SWAP", "N2"):
            b = rng.choice([i for i in range(n) if i != a])
            c.add_gate(g, a - n * (rng.random() < .2), b, **({"prob": .5} if g == "N2" else {}))
        elif g == "N1":
            c.add_gate(g, a, **rng.choice([{"prob": .5}, {"prob": .3, "noise_channel": "f"}, {"prob": .3, "noise_channel": "p"},
                                           {"pauli_probs": {(1, 0): .4, (q - 1, 1): .3}}]))
        elif g == "MUL":
            c.add_gate(g, a, a=q - 1)
        elif g == "TICK":
            c.add_gate(g)
        elif g == "DECISION":
            c.add_gate("M", a)
            c.add_gate(g, index=0, rec=-1)
        else:
            c.add_gate(g, a)
    c.add_gate("M", list(range(n)))
    return c


def split(c, parts):
    """The circuits of a program that runs the operations of c."""
    operations, cuts = list(c.operations), [len(c.operations) * i // parts for i in range(parts + 1)]
    out = []
    for lo, hi in zip(cuts, cuts[1:]):
        own = Circuit(c.num_qudits, c.dimension)
        own.operations = operations[lo:hi]
        out.append(own)
    return out


def program_of(circuits):
    p = Program(circuits[0])
    for own in circuits[1:]:
        p.append_circuit(own)
    return p


def shots(circuits, seed, verbose=False):
    """
    What the calls for one shot give and leave for a seed. Each starts from the same generators. At a prime q simulate() has
    draws of its own, which tests/test_symbol_simulate.py checks, and force_tableau=True has those of the others.
    """
    out, forced = [], isprime(circuits[0].dimension)
    for call in (lambda p: [(r.qudit_index, r.deterministic, r.measurement_value) for r in p.simulate(force_tableau=forced)],
                 lambda p: [(r.qudit_index, r.deterministic, r.measurement_value) for r in p.simulate(record_tableau=True)],
                 lambda p: p.sample_measurements(1, method="tableau").tolist(),
                 lambda p: p.sample_measurements(1, method="tableau", dtype=np.uint64).tolist(),
                 lambda p: p.sample_measurements(3, method="tableau")[:1].tolist()):
        random.seed(seed)
        np.random.seed(seed)
        p = program_of(circuits)
        got = call(p)
        left = None
        if len(out) < 4:        # the last call leaves the last of its shots
            left = ([[r.measurement_value for one in own for r in one] for own in p.measurement_results],
                    [getattr(p.stabilizer_tableau, name).tolist() for name in BLOCKS], random.getstate(), np.random.get_state()[1].tolist())
        out.append((got, left))
    assert out[0] == out[1] and out[2] == out[3] and out[2][0] == out[4][0] and out[0][1] == out[2][1]
    return out


@pytest.mark.parametrize("q", [4, 6, 12, 5])
def test_the_shot_of_a_seed_is_the_same_by_every_way(q, monkeypatch):
    rng, values = random.Random(q), set()
    small = Circuit(1, q)
    small.add_gate("H", 0)
    small.add_gate("M", 0)
    cases = [small] * 8 + [random_circuit(q, 2 + k % 3, 30, rng) for k in range(12)]
    for seed, c in enumerate(cases):
        found = []
        for native in NATIVE:
            with monkeypatch.context() as patch:
                if not native:
                    patch.setattr(_backend, "_native", lambda: None)
                found += [shots([c], seed), shots(split(c, 2), seed), shots(split(c, 5), seed)]
        assert all(one == found[0] for one in found)
        if c is small:
            values.add(found[0][2][0][0][0])
    assert len(values) > 2


def taken_away(function) -> set:
    """(file, line) of what `function` does in its last `finally`."""
    lines, first = inspect.getsourcelines(function)
    at = max(i for i, line in enumerate(lines) if line.strip() == "finally:")
    return {(function.__code__.co_filename, first + at + 1)}


def stopped(work, number: int):
    """
    The KeyboardInterrupt that work() gets at the line or return `number` of sdim or contextlib, with its traceback, or None if
    it ends before. A trace function can raise before the first line of a `finally`, where no signal handler runs, so not there.
    Nor at the lines of keeps_a_lock.
    """
    left = taken_away(_draws.with_chosen_outcomes) | taken_away(_draws.with_private_draws) | taken_away(Program._parted_shots)
    left, seen = left | taken_away(Program._simulate) | taken_away(_backend.with_shared_fields), 0
    places = str(pathlib.Path(sdim.__file__).parent), contextlib.__file__

    injected = KeyboardInterrupt()
    in_generator = False
    reported = []
    previous = sys.unraisablehook

    def unraisable(report):
        # Closing a generator reports an exception from the trace function instead of raising it to work().
        # Python 3.14 supplies a message and no object when a generator closes.
        if report.exc_value is injected and (inspect.isgenerator(report.object) or (
                in_generator and report.object is None and (report.err_msg or "").startswith("Exception ignored while closing generator "))):
            reported.append(report.exc_traceback)
        else:
            previous(report)

    def trace(frame, event, _):
        nonlocal seen, in_generator
        if not frame.f_code.co_filename.startswith(places):
            return None
        if event in ("line", "return") and not keeps_a_lock(frame) and (frame.f_code.co_filename, frame.f_lineno) not in left:
            seen += 1
            if seen == number:
                sys.settrace(None)
                in_generator = bool(frame.f_code.co_flags & inspect.CO_GENERATOR)
                raise injected
        return trace

    old = sys.gettrace()
    try:
        sys.unraisablehook = unraisable
        sys.settrace(trace)
        work()
    except KeyboardInterrupt as error:
        if error is not injected:
            raise
        assert not reported
        return error
    else:
        assert len(reported) == int(seen == number), (number, seen)
        if reported:
            assert reported[0] is not None
            return injected.with_traceback(reported.pop())
        return None
    finally:
        try:
            sys.settrace(old)
        finally:
            sys.unraisablehook = previous
            del injected


@pytest.mark.parametrize("call", ["shot", "fixed reference"])
def test_a_stopped_call_leaves_no_outcomes_behind(call, monkeypatch):
    """After Ctrl+C at any line, while somebody keeps the traceback, the next shots are what they would have been."""
    monkeypatch.setattr(_backend, "_native", lambda: None)
    c = Circuit(1, 6)
    c.add_gate("H", 0)
    c.add_gate("N1", 0, prob=.9)
    c.add_gate("M", 0)

    def ready():
        random.seed(5)
        np.random.seed(5)
        p = Program(c)
        if call == "fixed reference":
            p.sample_detectors(2)
            p.sample_detectors(2)
        return p

    def run(p):
        return p.measurement_results if call == "fixed reference" else p.simulate()

    def usual(p):
        random.seed(6)
        np.random.seed(6)
        with monkeypatch.context() as patch:
            patch.setattr("sdim._streams.COMPOSITE", False)
            return repr(p.simulate())
    p = ready()
    run(p)
    want, number, kept = usual(p), 1, []
    while (error := stopped(lambda p=ready(): run(p), number)) is not None:
        kept.append(error)
        assert _draws.outcome_chooser() is None and _draws.outcome_generator() is random, number
        number += 1
    for number in range(1, number, 7):
        p = ready()
        kept.append(stopped(lambda: run(p), number))
        assert usual(p) == want, number
    assert len(kept) > 100


@pytest.mark.parametrize("shots", [1, 3])
@pytest.mark.parametrize("native", [True, False])
@pytest.mark.parametrize("q", [2, 3, 6])
@pytest.mark.parametrize("kind", ["plain", "subclass", "events"])
def test_a_stopped_shot_leaves_a_program_with_results_and_a_tableau(q, native, shots, kind, monkeypatch):
    """After Ctrl+C at any line of a tableau shot the program has a tableau and results, and its next shots are right."""
    if native and _backend._native() is None:
        pytest.skip("needs the extension")
    if not native:
        monkeypatch.setattr(_backend, "_native", lambda: None)
    c = Circuit(2, q)
    for name, where in (("H", (0,)), ("CNOT", (0, 1)), ("N1", (0,)), ("M", (0,)), ("M", (1,))):
        c.add_gate(name, *where, **({"prob": .5} if name == "N1" else {}))

    def seed(k):
        random.seed(k)
        np.random.seed(k)

    class Sub(Program):
        pass

    monkeypatch.setattr("sdim._streams.EVENTS", kind == "events")
    make = Sub if kind == "subclass" else Program
    calls = {"array": lambda p: p.sample_measurements(shots, method="tableau"), "simulate": lambda p: p.simulate(shots=shots)}
    if kind == "events":
        calls["frames"] = lambda p: p.sample_measurements(shots)
    for name, call in calls.items():
        used = make(c)
        for _ in range(2):              # a kept runner takes other ways
            seed(1)
            call(used)
        seed(2)
        want = make(c).sample_measurements(3, method="tableau").tolist()
        hits = 0
        for start in ("new", "read", "unread", "frames"):
            number = 1
            while True:
                p = make(c)
                seed(3)
                if start == "frames":           # a reference shot that nobody has read
                    p.sample_detectors(2)
                    p.sample_detectors(2)
                elif start != "new":
                    call(p)
                if start == "read":
                    assert p.stabilizer_tableau is not None and p.measurement_results is not None
                if stopped(lambda: call(p), number) is None:
                    break
                hits += 1
                at = name, start, number
                tableau, results = p.stabilizer_tableau, p.measurement_results
                assert tableau is not None and tableau.num_qudits == 2, at
                assert results is not None and len(results) in (0, 2), at
                seed(2)
                assert p.sample_measurements(3, method="tableau").tolist() == want, at
                number += 1 + number // 15
        assert hits > 30
