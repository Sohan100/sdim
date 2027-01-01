"""
Reads and builds at the largest dimensions: q = 2**31 - 1, which is prime, and the composite 2**31 - 2 and 2**31 - 3,
where sdim builds and simulates but reads no Stim text. The C++ extension, numba and plain Python must give the same.
"""
import copy
import os
import pickle
import random
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import sdim
from sdim import Circuit, Program, _backend, _lazy_jit  # noqa: F401  (the last two for the script below)
from sdim.dem import DetectorErrorModel
from sdim.stim_io import from_stim

sys.path[:0] = [os.path.dirname(os.path.abspath(__file__))]
try:
    from test_circuit_build_paths import _reference, Spec, build, to_sdim
finally:
    del sys.path[:1]

PRIME = 2 ** 31 - 1
DIMENSIONS = (PRIME, 2 ** 31 - 2, 2 ** 31 - 3)
SPECS = {"surface": dict(family="surface", L=3, noise="dep"), "repetition": dict(family="repetition", L=5, noise="dep"),
         "fresh": dict(family="surface", L=3, noise="dep1", fresh_ancillas=True)}
TEXTS = {
    "loop": "R 0 1 2\nREPEAT 30 {\n CX 0 1\n H 2\n DEPOLARIZE2(0.05) 0 1\n MR 1\n DETECTOR rec[-1]\n}\nM 0 1 2\n"
            "DETECTOR rec[-3]\nOBSERVABLE_INCLUDE(0) rec[-3]\n",
    "random": "H 0\nCX 0 1\nX_ERROR(0.25) 1\nM 0 1\n",
    "empty": "",
    "feedback": "M 0\nCX rec[-1] 1\nM 1\n",
    "qubits only": "R 0 1\nMPP X0*X1\nM 0\n",
    "refused": "H 0\nFROB 0\n",
}
ONE, TWO = ("H", "P", "X", "Z"), ("CNOT", "CZ")


def instructions(circuit):
    return [(o.name, o.gate_id, o.qudit_index, o.target_index, o.params, {k: type(v) for k, v in (o.params or {}).items()})
            for o in circuit.operations]


def there_and_back(q, seed, bulk):
    """A random Clifford circuit and then its inverse, so every measurement gives the 0 that the qudit began with."""
    rng, circuit = random.Random(seed), Circuit(4, q)
    gates = [(rng.choice(ONE + TWO), rng.choice(("", "_INV")), rng.sample(range(4), 2)) for _ in range(40)]
    back = [(name, "" if inverse else "_INV", qudits) for name, inverse, qudits in reversed(gates)]
    for name, inverse, qudits in gates + back:
        qudits = qudits[:1 if name in ONE else 2]
        if bulk:
            circuit.add_gates(name + inverse, *([i] for i in qudits))
        else:
            circuit.add_gate(name + inverse, *qudits)
    for i in range(4):
        circuit.add_gate("M", i)
    return circuit


def parameters_near(q):
    """(circuit, what each call gave) for parameters at, below and above q."""
    circuit, out = Circuit(3, q), []
    for name, qudits, params in (
            ("MUL", (0,), {"a": q - 1}), ("MUL", (1,), {"a": q + 1}), ("MUL", (0,), {"a": q}), ("MUL", (0,), {"a": q - 2}),
            ("N1", (0,), {"prob": 0.25, "noise_channel": "f"}), ("N1", ([0, 2],), {"prob": 0.25, "noise_channel": "d"}),
            ("N2", (0, 1), {"prob": 0.1}), ("N1", (1,), {"pauli_probs": {f"X^{q - 1}": 0.1, "Z": 0.2}}), ("N1", (0,), {"prob": 1.5}),
            ("M", ([0, 1, 2],), {}), ("DETECTOR", (), {"expr": f"{q - 1}*rec[0] + rec[1]"}),
            ("DETECTOR", (), {"expr": f"rec[0] - rec[1] + {q}"}), ("LOGICAL_OBSERVABLE", (), {"expr": f"{q - 2}*rec[2]"})):
        for add in (circuit.add_gate, circuit.add_gates):
            try:
                add(name, *qudits, **params)
                out.append("added")
            except Exception as error:
                out.append(f"{type(error).__name__}: {error}")
    return circuit, out


def values(results):
    """The measured values in what `simulate` returns."""
    if hasattr(results, "measurement_value"):
        return [int(results.measurement_value)]
    return [v for r in results for v in values(r)] if isinstance(results, (list, tuple)) else []


def uses(circuit):
    def drawn(call):
        np.random.seed(5)
        random.seed(5)
        return call()

    yield "copies", lambda: [instructions(c) for c in (copy.copy(circuit), copy.deepcopy(circuit), circuit.copy(),
                                                       pickle.loads(pickle.dumps(circuit)), circuit * 2, circuit + circuit)]
    yield "simulate", lambda: drawn(lambda: values(Program(circuit).simulate(shots=3)))
    yield "detectors", lambda: drawn(lambda: [a.tolist() for a in Program(circuit).sample_detectors(30)])
    yield "model", lambda: str(DetectorErrorModel.from_circuit(circuit))
    yield "sampler", lambda: [np.asarray(a).tolist() for a in DetectorErrorModel.from_circuit(circuit).compile_sampler(seed=1).sample(30)]


def everything():
    """(name, outcome) of every read and build and of its uses."""
    def outcome(call):
        try:
            return repr(call())
        except Exception as error:
            return f"{type(error).__name__}: {error}"

    def cases():
        for q in DIMENSIONS:
            for name, text in TEXTS.items():
                yield f"read {q} {name}", lambda: from_stim(text, q)
            for name, spec in SPECS.items():
                yield f"build {q} {name}", lambda: to_sdim(build(Spec(**spec, d=q, p=0.05)))
            yield f"parameters {q}", lambda: parameters_near(q)[0]
            yield f"parameters {q} said", lambda: parameters_near(q)[1]

    for name, make in cases():
        try:
            circuit = make()
        except Exception as error:
            yield name, f"{type(error).__name__}: {error}"
            continue
        if not isinstance(circuit, Circuit):
            yield name, repr(circuit)
            continue
        for use, call in uses(circuit):
            yield f"{name} {use}", outcome(call)
        yield name, outcome(lambda: instructions(circuit))


def test_every_backend_gives_what_plain_python_gives():
    """The backend of this process, the extension or the compiled numba code, against Python with neither of them."""
    script = "import sys; sys.path.insert(0, sys.argv[1]); import test_largest_dimension as t\n" \
             "for case in t.everything(): print(ascii(case))\nprint(t._backend._native(), t._lazy_jit.jit_enabled())"
    run = subprocess.run([sys.executable, "-W", "ignore", "-c", script, os.path.dirname(os.path.abspath(__file__))],
                         capture_output=True, text=True, timeout=300,
                         env={**os.environ, "PYTHONPATH": str(Path(sdim.__file__).parents[1]), "SDIM_NO_NATIVE": "1", "NUMBA_DISABLE_JIT": "1"})
    assert not run.returncode, run.stderr
    *plain, how = run.stdout.splitlines()
    assert how == "None False"
    here = [ascii(case) for case in everything()]
    assert len(here) == len(plain) > 80
    for one, two in zip(here, plain):
        assert one == two


@pytest.mark.parametrize("q", DIMENSIONS)
@pytest.mark.parametrize("name", SPECS)
def test_a_build_equals_the_constructor_s(q, name):
    ir = build(Spec(**SPECS[name], d=q, p=0.05))
    assert instructions(to_sdim(ir)) == instructions(_reference(ir))


@pytest.mark.parametrize("q", DIMENSIONS)
@pytest.mark.parametrize("bulk", (False, True))
def test_a_circuit_and_its_inverse_measure_zero(q, bulk):
    for seed in range(4):
        circuit = there_and_back(q, seed, bulk)
        assert values(Program(circuit).simulate(shots=3)) == [0] * 12
        assert values(Program(pickle.loads(pickle.dumps(circuit))).simulate()) == [0] * 4


@pytest.mark.parametrize("q", DIMENSIONS)
@pytest.mark.parametrize("name", SPECS)
def test_the_detectors_of_a_code(q, name):
    """Without noise all are 0, and with noise they are values mod q and not only small ones."""
    for p in (0, 0.05):
        circuit = to_sdim(build(Spec(**SPECS[name], d=q, p=p)))
        samples = [Program(circuit).sample_detectors(200)]
        if q == PRIME:
            samples.append(DetectorErrorModel.from_circuit(circuit).compile_sampler(seed=1).sample(200)[:2])
        for detectors, observables in samples:
            both = np.hstack([detectors, observables])
            assert both.shape[1] > 1 and both.min() == 0
            assert 2 ** 16 < both.max() < q if p else not both.any()


@pytest.mark.parametrize("q", DIMENSIONS)
def test_parameters_near_the_dimension(q):
    circuit, said = parameters_near(q)
    assert said[:4] == ["added"] * 4                            # q - 1 and q + 1
    assert said[4] == said[5] and "not coprime" in said[4]      # q
    assert said[16] == said[17] and "Error" in said[16]         # a probability of 1.5
    assert said[18:] == ["added"] * 8


def refusal(text, dimension, **how):
    with pytest.raises(ValueError) as caught:
        from_stim(text, dimension, **how)
    assert type(caught.value) is ValueError
    return str(caught.value)


@pytest.mark.parametrize("dimension", (2 ** 31 + 11, 2.0 ** 31 + 11, np.int64(2 ** 31 + 11), 2 ** 61 - 1, 2 ** 64 + 13, 2 ** 89 - 1), ids=repr)
@pytest.mark.parametrize("text", ("H 0\nM 0\n", "", "FROB 0\n", TEXTS["loop"]))
@pytest.mark.parametrize("return_info", (False, True))
def test_a_prime_of_2_to_the_31_or_more_is_refused(dimension, text, return_info):
    assert refusal(text, dimension, return_info=return_info) == "Dimension must be less than 2**31"
    with pytest.raises(ValueError, match=r"^Dimension must be less than 2\*\*31$"):
        Circuit(1, dimension)


def test_the_other_dimensions_say_what_they_said():
    assert from_stim("H 0\n", 2 ** 31 - 2).dimension == 2 ** 31 - 2
    for dimension in (2 ** 31, 2 ** 31 + 12, 2 ** 64, 1, 0, -5, True):
        assert refusal("H 0\n", dimension) == f"from_stim reads a circuit at a prime dimension q (2, 3, 5, ...), not {dimension!r}"
    for dimension in (PRIME, float(PRIME), str(PRIME), np.int64(PRIME)):
        read = from_stim("H 0\n", dimension).dimension
        assert type(read) is int and read == PRIME


def test_the_command_line_says_the_same(tmp_path, capsys):
    from sdim.__main__ import main
    path = tmp_path / "c.stim"
    path.write_text(TEXTS["loop"], encoding="utf-8")
    assert main(["detect", "--in", str(path), "--shots", "2", "--dimension", str(2 ** 31 + 11)]) == 2
    out, err = capsys.readouterr()
    assert not out and err.strip() == "Dimension must be less than 2**31"
