"""`explain_errors` on the circuit object against the way through Python, which a build without the extension takes."""

import signal
import subprocess
import sys

from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

from sdim import Circuit, _backend, _error_index, _region_index, stim_io
from sdim._circuit_core import readable_core
from sdim._explain import _explain, explain_errors
from sdim._flows import flow_generators
from sdim.dem import DetectorErrorModel

from ._clifford_circuits import random_gates

pytestmark = pytest.mark.skipif(_backend._native() is None, reason="needs the extension")

DIMENSIONS = [2, 3, 4, 5, 7, 2147483647]
INVERSE = {"H": "H_INV", "H_INV": "H", "P": "P_INV", "P_INV": "P", "X": "X_INV", "X_INV": "X", "Z": "Z_INV",
           "Z_INV": "Z", "CNOT": "CNOT_INV", "CNOT_INV": "CNOT", "CZ": "CZ_INV", "CZ_INV": "CZ", "SWAP": "SWAP"}


def _noise(rng, circuit, tables=True):
    n, q = circuit.num_qudits, circuit.dimension
    kind = str(rng.choice(["f", "p", "d", "d2", "class", "table", "class2", "table2"][:None if tables else 4]))
    first = int(rng.integers(n))
    pair = rng.choice(n, 2, replace=False).tolist() if n > 1 else None
    if kind == "d2" and pair:
        circuit.add_gate("N2", *pair, prob=0.01)
    elif kind == "class":
        circuit.add_gate("N1", first, pauli_probs=[{"X*": 0.01, "Z*": 0.02, "X*Z*": 0.005}, {"X*": 0.01}, {"Z*": 0.01}][int(rng.integers(3))])
    elif kind == "table":
        a, b = 1 + int(rng.integers(q - 1)), int(rng.integers(q))
        circuit.add_gate("N1", first, pauli_probs={(a, b): 0.01, (0, a): 0.02})
    elif kind == "class2" and pair:
        circuit.add_gate("N2", *pair, pauli_probs={"X*,I": 0.01, "I,Z*": 0.02, "X*,Z*": 0.005} if rng.random() < 0.5 else {"Z*,I": 0.01})
    elif kind == "table2" and pair:
        if q <= 3 and rng.random() < 0.5:
            dist = [0.0] * q ** 4
            for entry in rng.integers(1, q ** 4, 5).tolist():
                dist[entry] += 0.02
            circuit.add_gate("N2", *pair, prob_dist=[1 - sum(dist)] + dist[1:])
        else:
            row = tuple(int(v) for v in rng.integers(0, min(q, 1 << 20), 4))
            circuit.add_gate("N2", *pair, pauli_probs={row: 0.01, (0, 1, 0, 0): 0.01} if any(row) else {(1, 0, 0, 1): 0.01})
    else:
        circuit.add_gate("N1", [first, int(rng.integers(n))], prob=0.01, noise_channel=kind if kind in "fpd" else "d")


def _gates(rng, circuit, block, noise):
    for name, qudits in block:
        circuit.add_gate(name, *qudits)
        if rng.random() < noise:
            _noise(rng, circuit)
        if rng.random() < 0.15:
            circuit.add_gate("TICK")
        if rng.random() < 0.1:
            circuit.add_gate("I", int(rng.integers(circuit.num_qudits)))
        if circuit.dimension > 2 and rng.random() < 0.1:
            a = 2 + int(rng.integers(min(circuit.dimension - 2, 1000)))
            if np.gcd(a, circuit.dimension) == 1:
                k = int(rng.integers(circuit.num_qudits))
                circuit.add_gate("MUL", k, a=a)
                circuit.add_gate("MUL", k, a=pow(a, -1, circuit.dimension))


def _determined(rng, circuit):
    """Adds detectors and observables that sum records whose sum is fixed, as the flows of the circuit say."""
    q = circuit.dimension
    sums = [f.records for f in flow_generators(circuit) if not f.input.factors and not f.output.factors]
    total = circuit.count_measurements() if hasattr(circuit, "count_measurements") else None
    if total is None:
        total = sum(op.name in ("M", "M_X") for op in circuit.operations)
    for records in sums:
        scale = 1 + int(rng.integers(min(q - 1, 1000)))
        terms = [f"{c * scale % q}*rec[{r - total}]" for r, c in records.items() if c * scale % q]
        circuit.add_gate("DETECTOR" if rng.random() < 0.8 else "LOGICAL_OBSERVABLE", expr=" + ".join(terms) or "0")
        if rng.random() < 0.1:
            circuit.add_gate("TICK")


def flat_circuit(rng, q):
    """Any Clifford gates and measurements after a reset of every qudit."""
    n = int(rng.integers(1, 7))
    circuit = Circuit(n, q)
    circuit.add_gate("RESET", list(range(n)))
    for _ in range(int(rng.integers(1, 5))):
        block = random_gates(rng, n, int(rng.integers(1, 8)))
        if n == 1:
            block = [(name, qudits) for name, qudits in block if len(qudits) == 1]
        _gates(rng, circuit, block, 0.4)
        for k in range(n):
            if rng.random() < 0.5:
                circuit.add_gate(str(rng.choice(["M", "M_X", "RESET", "M"])), k)
    circuit.add_gate("M", list(range(n)))
    if q in (2, 3, 5, 7, 2147483647):
        _determined(rng, circuit)
    return circuit


def looped_circuit(rng, q, rounds=None):
    """Rounds that measure ancillas, compare them with the round before, and leave the state as it was."""
    n = int(rng.integers(2, 7))
    data = list(range(n - 1 if rng.random() < 0.5 and n > 2 else n))
    out = Circuit(n, q)
    out.add_gate("RESET", list(range(n)))
    out.add_gate("M", data)
    body = Circuit(n, q)
    for part in range(int(rng.integers(1, 3))):
        block = [(name, qudits) for name, qudits in random_gates(rng, n, int(rng.integers(1, 6))) if set(qudits) <= set(data)]
        inner = Circuit(n, q)
        _gates(rng, inner, block + [(INVERSE[name], qudits) for name, qudits in block[::-1]], 0.35)
        inner.add_gate("M", data)
        m = len(data)
        for k in range(m):
            if rng.random() < 0.7:
                inner.add_gate("DETECTOR", expr=f"rec[{k - m}] + {q - 1}*rec[{k - 2 * m}]" if rng.random() < 0.5 else f"rec[{k - m}]")
        if rng.random() < 0.3:
            inner.add_gate("RESET", int(rng.choice(data)))
        times = int(rng.integers(1, 11)) if rng.random() < 0.4 else 1
        body += inner * times if times > 1 else inner
    if rng.random() < 0.15:
        body.add_gate("LOGICAL_OBSERVABLE", expr="rec[-1]")
    if rng.random() < 0.3:
        _noise(rng, out)
    out += body * (rounds or int(rng.choice([2, 3, 5, 9, 14])))
    if rng.random() < 0.5:
        _noise(rng, out)
    out.add_gate("M", list(range(n)))
    out.add_gate("DETECTOR", expr=f"rec[-{n}]")
    out.add_gate("LOGICAL_OBSERVABLE", expr="rec[-1]")
    return out


def _asked(rng, circuit, model):
    """Errors to explain: those of the model, sums of two, and some that nothing causes."""
    q, m = int(circuit.dimension), model.num_detectors
    out = []
    generators = [g for mechanism in model.mechanisms for g in mechanism.generators if g]
    for _ in range(12):
        target = {}
        for _ in range(int(rng.integers(1, 3))):
            if generators:
                scale = 1 + int(rng.integers(min(q - 1, 1000)))
                for t, v in generators[int(rng.integers(len(generators)))].items():
                    target[t] = target.get(t, 0) + scale * v
        out.append(SimpleNamespace(detectors={t: v for t, v in target.items() if t < m},
                                   observables={t - m: v for t, v in target.items() if t >= m}))
    out.append(SimpleNamespace(detectors={}, observables={}))
    out.append(SimpleNamespace(detectors={m + 5: 1}, observables={}))
    out.append(SimpleNamespace(detectors={0: 1}, observables={0: -1}))
    out.append(SimpleNamespace(detectors={}, observables={0: 1}))
    return out


def _flat_explain(*args):
    # Keep the reference targets independent of the folded walk used by the index.
    with patch("sdim.dem._repeated_model", lambda circuit, merge, unread: None):
        return _explain(*args)


def _same(circuit, errors, taken, **options):
    try:
        expected = _flat_explain(circuit, int(circuit.dimension), errors, options.get("one_location", False), options.get("info"))
    except Exception as error:
        with pytest.raises(type(error)) as raised:
            explain_errors(circuit, errors, **options)
        assert str(raised.value) == str(error)
        return
    found = explain_errors(circuit, errors, **options)
    taken[type(found) is not list] += 1
    assert list(found) == expected
    assert list(map(str, found)) == list(map(str, expected))


@pytest.mark.parametrize("q", [d for d in DIMENSIONS if d != 4])
@pytest.mark.parametrize("make", [flat_circuit, looped_circuit])
def test_equals_python(q, make):
    rng = np.random.default_rng([q, make is flat_circuit])
    taken = [0, 0]
    for _ in range(60):
        circuit = make(rng, q)
        _same(circuit, None, taken)
        try:
            model = DetectorErrorModel.from_circuit(circuit)
        except ValueError:
            continue
        errors = _asked(rng, circuit, model)
        for one in (False, True):
            _same(circuit, errors, taken, one_location=one)
        _same(circuit, model, taken, one_location=True)
    assert taken[1] > 5 * taken[0]


def test_composite_dimension_raises():
    with pytest.raises(ValueError, match="prime dimension"):
        explain_errors(flat_circuit(np.random.default_rng(1), 4))


def _all_ways(circuit, taken):
    _same(circuit, None, taken)
    _same(circuit, None, taken, one_location=True)


class _Own(Circuit):
    pass


@pytest.mark.parametrize("q", [2, 3, 5])
def test_circuits_that_were_made_in_other_ways(q):
    rng = np.random.default_rng([q, 9])
    taken = [0, 0]
    for _ in range(12):
        circuit = looped_circuit(rng, q)
        own = _Own(circuit.num_qudits, q)
        own += circuit
        _all_ways(own, taken)
        # The list of instructions was handed out, and code changes one that a loop shares.
        operations = circuit.operations
        _all_ways(circuit, taken)
        for op in operations:
            if op.name == "N1" and (op.params or {}).get("prob"):
                op.params["prob"] = 0.125
                break
        _all_ways(circuit, taken)
        # Joined after both were read, so that the numbers of the second part move.
        first, second = looped_circuit(rng, q), looped_circuit(rng, q)
        n = max(first.num_qudits, second.num_qudits)
        joined = Circuit(n, q)
        joined += first
        explain_errors(joined)
        joined += second
        _all_ways(joined, taken)
        joined.add_gate("TICK")
        _noise(rng, joined)
        joined.add_gate("M", list(range(n)))
        joined.add_gate("DETECTOR", expr="rec[-1]")
        _all_ways(joined, taken)
    assert taken[1]


@pytest.mark.parametrize("q", [2, 3])
def test_coordinates(q):
    rng = np.random.default_rng([q, 10])
    taken = [0, 0]
    for _ in range(12):
        circuit = looped_circuit(rng, q)
        count = DetectorErrorModel.from_circuit(circuit).num_detectors
        info = SimpleNamespace(qubit_coords={k: (float(k), 0.5) for k in range(circuit.num_qudits) if k != 1},
                               detector_coords=[(float(k), 1.0) if k % 3 else () for k in range(count)])
        _same(circuit, None, taken, info=info)
    assert not taken[0]


def test_reading_in_parts():
    found = explain_errors(looped_circuit(np.random.default_rng(3), 3, rounds=40))
    want = list(found)
    assert len(want) > 40 and found == want
    assert found[-1] == want[-1] and found[3:30] == want[3:30] and found[::-7] == want[::-7]
    assert found[5] is found[5] and found[5] is want[5]
    with pytest.raises(IndexError):
        found[len(want)]


@pytest.mark.parametrize("q", [2, 3])
def test_threads(q):
    circuit = looped_circuit(np.random.default_rng([q, 11]), q, rounds=60)
    want = _flat_explain(circuit, q, None, False, None)
    shared = explain_errors(circuit)
    with ThreadPoolExecutor(6) as pool:
        fresh = pool.map(lambda _: list(explain_errors(circuit)), range(12))
        read = list(pool.map(lambda _: list(shared), range(12)))
        assert all(errors == want for errors in fresh)
    assert all(errors == want for errors in read)
    # Threads that read the same error get the same object.
    assert all(a is b for errors in read for a, b in zip(errors, read[0]))


_INTERRUPTED = """
import signal
from types import SimpleNamespace
from sdim import Circuit
from sdim._explain import explain_errors

class Interrupted(Exception):
    pass

def handler(signum, frame):
    raise Interrupted

body = Circuit(1, 3)
body.add_gate("N1", 0, prob=0.01, noise_channel="f")
circuit = body * 1000
circuit.add_gate("M", 0)
circuit.add_gate("LOGICAL_OBSERVABLE", expr="rec[-1]")
errors = [SimpleNamespace(detectors={}, observables={0: 1})] * 100000
signal.signal(signal.SIGALRM, handler)
signal.setitimer(signal.ITIMER_REAL, 0.4)
try:
    explain_errors(circuit, errors)
    print("finished")
except Interrupted:
    print("interrupted")
signal.setitimer(signal.ITIMER_REAL, 0)
assert len(explain_errors(circuit, errors[:1])[0].locations) == 1000
"""


@pytest.mark.skipif(not hasattr(signal, "setitimer"), reason="needs signal.setitimer")
def test_a_signal_ends_the_search():
    done = subprocess.run([sys.executable, "-P", "-c", _INTERRUPTED], capture_output=True, text=True, timeout=300)
    assert (done.returncode, done.stdout.strip()) == (0, "interrupted"), done.stderr


def test_as_many_detectors_as_the_index_holds(monkeypatch):
    """The walk goes on beyond 2**30 - 1 detectors for the error model. Explanations and regions are left to Python there."""
    monkeypatch.setattr(stim_io, "MAX_INSTRUCTIONS", 2 ** 40)

    def answers(rounds):
        circuit = stim_io.from_stim(f"R 0 1\nM 1\nREPEAT {rounds} {{\nX_ERROR(0.01) 0\nTICK\nCX 0 1\nMR 1\nCX 0 1\nMR 1\n"
                                    "DETECTOR rec[-1] rec[-3]\n}\nM 0\nOBSERVABLE_INCLUDE(0) rec[-1]", 2)
        assert readable_core(circuit)[0].totals()[3] == rounds
        error = SimpleNamespace(detectors={rounds - 3: 1}, observables={0: 1})
        return (_error_index.explain(circuit, [error], False, None),
                _region_index.regions(circuit, [f"D{rounds - 3}"], None, False), _region_index.regions(circuit, None, None, False))

    for rounds in (20, 2 ** 30 - 1):
        explained, one, every = answers(rounds)
        assert [(at.tick, at.pauli.factors) for at in explained[0].locations] == [(rounds - 3, {0: (1, 0)})]
        assert {tick: pauli.factors for tick, pauli in one[f"D{rounds - 3}"].items()} == {rounds - 3: {0: (0, 1)}}
        assert one[f"D{rounds - 3}"] == every[f"D{rounds - 3}"]
    assert answers(2 ** 30) == (None, None, None)
    # And no model is written out for it.
    assert _error_index.explain(stim_io.from_stim("REPEAT 1073741824 {\nX_ERROR(0.1) 0\nMR 0\nDETECTOR rec[-1]\n}", 2), None,
                                False, None) is None
