"""
Tests of the C++ stages that `sdim.magic` compiles a circuit with (native/src/magic_compile.cpp).

Every stage must return the arrays of its Python counterpart, dtype included, on any input that the
counterpart takes, and a new process must not load numba for them.
"""
from __future__ import annotations

import _thread
import collections
import dataclasses
import itertools
import operator
import signal
import subprocess
import sys
import time
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from sdim import Circuit, _backend, _magic_merge, _magic_qubit, magic
from sdim.circuit import CircuitInstruction
from sdim import dem as dem_module
from sdim.dem import is_store
from sdim.stim_io import from_stim

from .test_magic_analysis import fixed_circuits, mutated_circuit, random_circuit
from .test_magic_model import noisy, noisy_memory

PRIMES = [2, 3, 5, 7, 65537, 2147483629]
ONE = [0, 1, 2, 3, 4, 5, 6, 7, 8, 14, 15, 16, 19, 22, 23, 24, 1000, 1001, 1002]
TWO = [9, 10, 11, 12, 13]
CIRCUITS = sorted((Path(__file__).parent / "testdata" / "xtim").rglob("*.stim"))


def random_sweep(rng, d: int, n_ops: int, n_qudits: int, n_targets: int, n_probes: int, feedback: bool = True):
    """Arguments of `_magic_kernel` for a random op list with records, feedback slots and every kind of probe."""
    codes = np.array([g for g in ONE if feedback or g < 1001] + (TWO if n_qudits > 1 else []))
    gid = rng.choice(codes, n_ops).astype(np.int64)
    qa = rng.integers(0, n_qudits, n_ops)
    qa[gid == 19] = -1
    qb = np.full(n_ops, -1, dtype=np.int64)
    two = np.isin(gid, TWO)
    qb[two] = (qa[two] + rng.integers(1, max(n_qudits, 2), two.sum())) % n_qudits
    slots = 3 if feedback else 0
    fed = gid >= 1001
    qb[fed] = rng.integers(0, max(slots, 1), fed.sum())
    record = np.isin(gid, (14, 15, 23, 24))
    if slots and fed.any():
        top = int(qb[fed].max()) + 1
        read = record & (rng.random(n_ops) < 0.4)
        qb[read] = rng.integers(0, top, read.sum())
    mul_a, mul_inv = np.ones(n_ops, dtype=np.int64), np.ones(n_ops, dtype=np.int64)
    for i in np.flatnonzero(gid == 22):
        mul_a[i] = int(rng.integers(1, d))
        mul_inv[i] = pow(int(mul_a[i]), -1, d)
    for i in np.flatnonzero(gid >= 1000):
        mul_a[i], mul_inv[i] = int(rng.integers(0 if gid[i] == 1000 else 1, d)), int(rng.integers(0, d))
    rec_of_op = np.full(n_ops, -1, dtype=np.int64)
    n_recs = int(record.sum())
    rec_of_op[record] = np.arange(n_recs)
    rows = [np.flatnonzero(rng.random(n_targets) < min(0.5, 3 / n_targets)) for _ in range(n_recs)]
    rptr = np.concatenate(([0], np.cumsum([len(r) for r in rows]))).astype(np.int64)
    rtgt = (np.concatenate(rows) if rows else np.zeros(0)).astype(np.int64)
    rcoef = rng.integers(1, d, len(rtgt))
    probe_op = rng.integers(-1, n_ops, n_probes)
    probe_qudit, probe_kind = rng.integers(0, n_qudits, n_probes), rng.integers(0, 2, n_probes)
    probe_dedupe = rng.choice([0, 1, 1, 2, 3], n_probes).astype(np.int64)
    visit = np.argsort(-probe_op, kind="stable")
    stop = int(rng.integers(0, n_probes + 1)) if rng.random() < 0.3 else 0
    return (gid, qa, qb, mul_a, mul_inv, rec_of_op, rptr, rtgt, rcoef, visit, probe_op, probe_qudit, probe_kind,
            probe_dedupe, d, n_qudits, n_targets, stop, int(rng.integers(0, n_targets)), int(rng.integers(1, 4)))


def assert_arrays(got, want):
    assert len(got) == len(want)
    for a, b in zip(got, want):
        assert type(a) is np.ndarray and a.dtype == b.dtype and a.shape == b.shape and a.flags.writeable
        np.testing.assert_array_equal(a, b)


@pytest.fixture
def native():
    module = _backend._native()
    if module is None:
        pytest.skip("needs sdim._native")
    return module


@pytest.mark.parametrize("d", PRIMES)
def test_sweep_returns_the_arrays_of_the_python_kernel(d, native):
    rng = np.random.default_rng(d)
    entries = repeats = 0
    for case in range(150):
        args = random_sweep(rng, d, int(rng.integers(0, 120)), int(rng.integers(1, 7)), int(rng.integers(1, 40)),
                            int(rng.integers(0, 60)), feedback=case % 2 == 0)
        got = native.magic_sweep(*args)
        assert got is not None
        assert_arrays(got, magic._magic_kernel_jit(*args))
        entries += len(got[1])
        repeats += int(((got[4] >= 0) & (got[4] != np.arange(len(got[4])))).sum())
    assert entries > 1000 and repeats > 100


@pytest.mark.parametrize("d", [3, 2147483629])
def test_sweep_of_a_long_circuit(d, native):
    """Enough rows for the pool to be compacted and the table of stored responses to grow."""
    rng = np.random.default_rng(1)
    args = random_sweep(rng, d, 6000, 40, 900, 5000)
    args = args[:17] + (0, 0, 2)
    assert_arrays(native.magic_sweep(*args), magic._magic_kernel_jit(*args))


def test_sweep_declines_what_it_cannot_read(native):
    """An index out of range must not be read. The Python kernel then takes the call."""
    args = random_sweep(np.random.default_rng(3), 5, 50, 4, 9, 20)
    assert native.magic_sweep(*args) is not None
    for place, value in [(1, 4), (1, -1), (5, 10 ** 6), (7, 9), (7, -1), (8, 5), (9, 20), (11, 99), (12, 2), (13, -1)]:
        bad = [a.copy() if isinstance(a, np.ndarray) else a for a in args]
        at = int(np.flatnonzero(np.isin(args[0], (14, 15)))[0]) if place in (1, 5) else 0
        bad[place][at] = value
        assert native.magic_sweep(*bad) is None, place
    assert native.magic_sweep(*args[:14], 2 ** 31, *args[15:]) is None


@pytest.mark.parametrize("d", [2, 3, 7])
@pytest.mark.parametrize("call", ["analyze", "model", "to_dem", "compile_sampler"])
def test_the_first_call_does_not_load_numba(d, call, native):
    code = f"""
import sys
import sdim
from sdim import magic
c = sdim.Circuit(2, {d})
for g in ("H", "T"):
    c.add_gate(g, 0)
c.add_gate("N1", 0, prob=0.01)
c.add_gate("T_INV", 0)
c.add_gate("H_INV", 0)
c.add_gate("CNOT", 0, 1)
c.add_gate("M", 0)
c.add_gate("DETECTOR", expr="rec[0]")
magic.{call}(c)
assert "numba" not in sys.modules
"""
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr[-2000:]


LONG = """
import sdim
def long_circuit():
    # More than 65,536 ops and probes and more than 4,096 qubits, with one pair of T gates.
    n = 4100
    every = list(range(n))
    c = sdim.Circuit(n, 2)
    for layer in range(18):
        c.add_gate("H", every)
        if layer == 9:
            c.add_gate("T", 0)
            c.add_gate("N1", 0, prob=0.01, noise_channel="f")
            c.add_gate("T_INV", 0)
        if layer % 2:
            c.add_gate("N1", every, prob=0.001)
    c.add_gate("M", every)
    for i in range(0, n, 41):
        c.add_gate("DETECTOR", expr=f"rec[{i - n}]")
    return c
"""


def test_a_long_qubit_circuit_does_not_load_numba(native):
    code = LONG + """
import sys
from sdim import magic
assert magic.compile_sampler(long_circuit(), seed=1).num_detectors == 100
assert "numba" not in sys.modules
"""
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr[-2000:]


def test_a_long_qubit_circuit_gives_the_model_of_python(native):
    space = {}
    exec(LONG, space)
    circuit = space["long_circuit"]()
    got = magic.to_dem(circuit)
    with _backend._without_native():
        want = magic.to_dem(circuit)
    assert str(got) == str(want) and "ERROR" in str(got)


# ------------------------------------------------------------------------------ the stages on real circuits
#: The Python functions with a C++ stage: (module, name).
STAGES = [(magic, "_record_rows"), (magic, "_gauge_rows"), (magic, "_column_basis"), (magic, "_build_chains"), (magic, "_net_run_kappas"), (magic, "_chain_sums"), (magic, "_gauge_shifts"),
          (magic, "_determinism"), (magic, "_build_model"), (magic, "_chain_rows"), (magic, "_sampler_arrays"), (_magic_qubit, "signs"), (_magic_qubit, "determinism")]


def run_quietly(function, args, kwargs):
    try:
        return function(*args, **kwargs)
    except (RuntimeError, ValueError) as error:
        return type(error), str(error)


def assert_same(got, want, where):
    assert type(got) is type(want) or isinstance(got, tuple) and isinstance(want, tuple), where
    if isinstance(want, (tuple, list)):
        assert len(got) == len(want), where
        for k, (a, b) in enumerate(zip(got, want)):
            assert_same(a, b, (where, k))
    elif isinstance(want, np.ndarray):
        assert got.dtype == want.dtype and got.shape == want.shape, (where, got, want)
        assert got.flags.writeable or not want.flags.writeable, where
        assert got.tobytes() == want.tobytes(), (where, got, want)
    elif isinstance(want, magic.MagicModel):
        assert got.analysis is want.analysis and len(got.tables) == len(want.tables), where
        assert all(a is b for a, b in zip(got.tables, want.tables)), where
        for field in dataclasses.fields(want):
            if field.name not in ("analysis", "tables"):
                assert_same(getattr(got, field.name), getattr(want, field.name), (where, field.name))
    else:
        assert got == want, where


@pytest.fixture
def compare_stages(native, monkeypatch):
    """Runs every call of a stage with and without the extension. Returns the number of comparisons by name."""
    seen: dict = {}
    stage = magic._native_stage

    def off(*args):
        return None

    def patch(module, name):
        function = getattr(module, name)

        def both(*args, **kwargs):
            answers = []
            taken = []
            with pytest.MonkeyPatch.context() as patched:
                patched.setattr(magic, "_native_stage", lambda *a: taken.append(stage(*a)) or taken[-1])
                answers.append(run_quietly(function, args, kwargs))
                assert taken and all(t is not None for t in taken), f"the extension did not take a call of {name}"
                patched.setattr(magic, "_native_stage", off)
                answers.append(run_quietly(function, args, kwargs))
            assert_same(*answers, name)
            seen[name] = seen.get(name, 0) + 1
            if isinstance(answers[0], tuple) and answers[0] and isinstance(answers[0][0], type):
                raise answers[0][0](answers[0][1])
            return answers[0]

        monkeypatch.setattr(module, name, both)

    for module, name in STAGES:
        patch(module, name)
    return seen


def compile_all(circuit):
    """The analysis and the unit faults of a circuit, also when its detectors are random."""
    for compress in (True, False):
        for chains in (True, False):
            try:
                analysis, faults = magic._analyze(circuit, compress, check=False, noise=True, chains=chains)
            except magic.MagicCircuitError:
                continue
            for merge in (True, False):
                magic.MagicSampler(magic._build_model(analysis, faults, merge))
    for merge in (True, False):
        try:
            magic.compile_sampler(circuit, merge=merge)
        except magic.MagicCircuitError:
            pass


@pytest.mark.parametrize("d", PRIMES[1:])
def test_stages_of_random_circuits(d, compare_stages):
    rng = np.random.default_rng(d)
    for seed in range(40 if d == 2 else 100):
        for circ in (random_circuit(d, seed), mutated_circuit(d, seed)):
            compile_all(noisy(circ, rng)[0])
    for circ in fixed_circuits(d):
        compile_all(noisy(circ, rng)[0])
    compile_all(noisy_memory(d, 3, 3))
    assert set(compare_stages) == {name for module, name in STAGES if module is magic}
    assert min(compare_stages.values()) >= 100


def random_qubit_text(rng) -> str:
    """A noisy qubit circuit in Stim's format with T gates, most of whose detectors are not random."""
    n = int(rng.integers(2, 6))
    lines, records = [], 0
    pairs = [int(v) for v in rng.permutation(n)]
    for _ in range(int(rng.integers(2, 7))):
        q, r = (int(v) for v in rng.choice(n, 2, replace=False))
        kind = int(rng.integers(6))
        if kind == 0:
            lines += [f"H {q}", f"T {q}", f"Z_ERROR(0.01) {q}", f"T_DAG {q}", f"H {q}"]
        elif kind == 1:
            lines += [f"T {q}", f"DEPOLARIZE1(0.02) {q}", f"S {q}"]
        elif kind == 2:
            lines += [f"CX {q} {r}", f"DEPOLARIZE2(0.03) {q} {r}", f"CZ {q} {r}"]
        elif kind == 3:
            lines += [f"M {q}", f"X_ERROR(0.1) {q}", f"M {q}"]
            records += 2
            lines.append("DETECTOR rec[-1] rec[-2]")
        elif kind == 4:
            lines += [f"MX {q}", f"T {q}", f"T {r}", f"MX {q}"]
            records += 2
            lines.append("DETECTOR rec[-1] rec[-2]")
        else:
            lines += [f"R {q}", f"H {q}", f"T_DAG {q}", f"Y_ERROR(0.05) {q}"]
    lines.append("M " + " ".join(map(str, pairs)))
    records += n
    for _ in range(3):
        size = int(rng.integers(1, min(records, 4) + 1))
        lines.append("DETECTOR " + " ".join(f"rec[-{int(k) + 1}]" for k in rng.choice(records, size, replace=False)))
    return "\n".join(lines) + "\n"


def test_stages_of_random_qubit_circuits(compare_stages):
    rng = np.random.default_rng(5)
    for _ in range(200):
        compile_all(from_stim(random_qubit_text(rng)))
    assert set(compare_stages) == {name for module, name in STAGES} - {"_determinism"}
    assert min(compare_stages.values()) >= 100


@pytest.mark.parametrize("path", CIRCUITS, ids=lambda path: path.stem)
def test_stages_of_the_stored_qubit_circuits(path, compare_stages):
    compile_all(from_stim(path.read_text()))
    assert compare_stages


# ------------------------------------------------------------------------------ circuits held in flat arrays
def as_store(circuit) -> Circuit:
    """The circuit built again with add_gate, so that it holds its gates in flat arrays."""
    out = Circuit(circuit.num_qudits, circuit.dimension)
    for instr in circuit.operations:
        qudits = [q for q in (instr.qudit_index, instr.target_index) if q is not None]
        out.add_gate(instr.name, *qudits, **instr.params)
    return out


def comparable(written: tuple) -> dict:
    """The parse of a circuit in one form, for both the readers of stores and of instructions."""
    names = ("d n_qudits gid qa qb mul_a mul_inv instruction t_qudit t_sign t_instr t_source t_parent noise rows "
             "n_det n_obs targets det_labels obs_labels").split()
    assert len(names) == len(written)
    out = dict(zip(names, written))
    out["noise"] = np.array(out["noise"], dtype=np.int64).reshape(-1, 3)
    out["targets"] = tuple(magic._record_rows(out["gid"], out["targets"], out["t_parent"], out["d"]))
    del out["rows"]
    return out


def python_parse(circuit) -> tuple:
    """`_Sweep._parse` without the extension's reader of whole circuits."""
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(magic, "_store_arguments", lambda *args: None)
        return magic._Sweep._parse(circuit)


def assert_same_parse(got, want) -> None:
    """Two parses hold the same arrays. The rows of the noise gates, which only the extension makes, are left out."""
    for name, value in comparable(want).items():
        assert_same(comparable(got)[name], value, name)


def check_store(circuit) -> bool:
    """
    Whether the extension reads a circuit, from its store and from its instructions alike.

    The parse and the noise must then be those of `_parse`.
    """
    store = as_store(circuit)
    d, n = int(circuit.dimension), circuit.num_qudits
    got = magic._parse_store(store, d, n)
    if got is None:
        return False
    assert is_store(store.__dict__["operations"])
    circuit.operations
    want, listed = python_parse(circuit), magic._parse_store(circuit, d, n)
    assert want[14] is None and listed is not None
    assert_same_parse(got, want)
    assert_same_parse(listed, want)
    assert list(map(list, got[14])) == list(map(list, listed[14]))
    rows = magic._read_noise_rows(circuit, SimpleNamespace(noise=want[13], dimension=d, num_qudits=n))
    assert list(map(list, got[14])) == list(map(list, rows))
    return True


@pytest.mark.parametrize("d", PRIMES)
def test_a_store_is_read_like_its_instructions(d, native):
    rng = np.random.default_rng(d)
    read = 0
    for seed in range(60):
        base = random_circuit(d, seed) if d != 2 else None
        circuit = (from_stim(random_qubit_text(rng)) if d == 2
                   else noisy(base, rng, kinds=("d", "f", "p", "d2") if seed % 2 else ("d", "t1", "t2"))[0])
        circuit.operations
        read += check_store(circuit)
    assert read >= 30


def test_a_store_with_negative_qudits_loops_of_calls_and_labels(native):
    circuit = Circuit(4, 5)
    circuit.add_gate("H", [0, -1])
    circuit.add_gate("I", 2)
    circuit.add_gate("T", [-1, 1, -1])
    circuit.add_gate("N1", [0, -2], prob=0.01, noise_channel="f")
    circuit.add_gate("CNOT", [0, -1], [-2, 1])
    circuit.add_gate("RESET", -1)
    circuit.add_gate("T_INV", [3, 1])
    circuit.add_gate("MUL", [1, 2], a=-3)
    circuit.add_gate("N2", 1, -1, prob=0.02)
    circuit.add_gate("M", [0, 1, 2])
    circuit.add_gate("M_X", 3)
    circuit.add_gate("LOGICAL_OBSERVABLE", expr="rec[-1] - rec[-2]", label="last")
    circuit.add_gate("DETECTOR", expr="2*rec[-4] + 3*rec[-3] + 2*rec[-4]", label="first")
    circuit.add_gate("DETECTOR", expr="rec[0] - rec[0]")
    twin = Circuit(4, 5)
    twin.operations = list(as_store(circuit).operations)
    assert check_store(twin)


@pytest.mark.parametrize("change", ["qudit", "twice", "probability", "table", "record", "expression", "mixed"])
def test_a_store_that_needs_the_python_reader(change, native):
    """The extension declines, and both forms of the circuit then give the same model or the same error."""
    def build():
        circuit = Circuit(3, 3)
        circuit.add_gate("H", 0)
        circuit.add_gate("T", 0)
        if change == "qudit":
            circuit.add_gate("T", 3)
        elif change == "twice":
            circuit.add_gate("N2", 1, -2, prob=0.1)
        elif change == "probability":
            circuit.add_gate("N1", 1, prob=0.99)
        elif change == "table":
            circuit.add_gate("N1", 1, pauli_probs={(1, 0): 0.1, (2, 1): 0.05})
        elif change == "record":
            circuit.add_gate("CNOT", "rec[-1]", 1)
        circuit.add_gate("T_INV", 0)
        circuit.add_gate("H_INV", 0)
        circuit.add_gate("M", [0, 1])
        circuit.add_gate("DETECTOR", expr={"expression": "rec[0]*rec[1]", "mixed": "rec[0] + 0*rec[-1]"}.get(change, "rec[0]"))
        return circuit

    def answer(circuit):
        try:
            model = magic.model(circuit)
        except (ValueError, IndexError) as error:
            return type(error), str(error)
        return model.probability.tolist(), model.f_target.tolist(), model.tau_axis.tolist()

    store, listed = build(), build()
    listed.operations
    assert magic._parse_store(store, 3, 3) is None
    assert magic._parse_store(listed, 3, 3) is None
    assert answer(store) == answer(listed)


@pytest.mark.parametrize("d", PRIMES)
def test_a_store_with_decomposed_gates_and_feedback(d, native):
    rng = np.random.default_rng(d + 1)
    for _ in range(12):
        circuit = Circuit(4, d)
        circuit.add_gate("OUTPUT_QUBITS", name="out", qudits=[0, 1])
        records = 0
        for _ in range(30):
            a, b, c = (int(q) for q in rng.permutation(4)[:3])
            kind = int(rng.integers(12))
            if kind < 3:
                circuit.add_gate(("CS", "CS_INV", "CH")[kind], a, b)
            elif kind == 3:
                circuit.add_gate("CCZ", [a, b, c])
            elif kind < 6:
                circuit.add_gate(("TPP", "TPP_INV")[kind - 4], pauli=f"X{a}*Z{b}*Y{c}")
            elif kind == 6:
                circuit.add_gate(("SPP", "SPP_INV")[a % 2], pauli=f"Z{a}*Y{b}")
            elif kind == 7:
                circuit.add_gate(("M", "M_X", "RESET")[a % 3], b)
                records += a % 3 != 2
            elif kind == 8 and records:
                name = ("CNOT", "CNOT_INV", "CZ", "CZ_INV", "CY")[int(rng.integers(5))]
                k = int(rng.integers(records))
                circuit.add_gate(name, f"rec[{k - records if a % 2 else k}]", b)
            elif kind == 9:
                circuit.add_gate(("T", "T_INV")[a % 2], b)
            elif kind == 10:
                circuit.add_gate("N1", a, prob=0.01, noise_channel="d")
            else:
                circuit.add_gate("CNOT", a, b)
        circuit.add_gate("M", [0, 1, 2, 3])
        circuit.add_gate("DETECTOR", expr="rec[-1] - rec[-2]")
        listed = Circuit(4, d)
        store = magic._parse_store(circuit, d, 4)
        listed.operations = list(circuit.operations)
        assert store is not None
        want = python_parse(listed)
        assert_same_parse(store, want)
        assert_same_parse(magic._parse_store(listed, d, 4), want)


class OtherInstruction(CircuitInstruction):
    pass


class OtherInt(int):
    pass


def no_params(*args):
    instruction = CircuitInstruction(*args, params={})
    instruction.params = None
    return instruction


#: Changes to the T gate (instruction 1), the noise gate (2), the detector (6) or the list, and whether the
#: extension still reads the circuit.
EDITS = {
    "nothing": (lambda ops: None, True),
    "no params": (lambda ops: setattr(ops[1], "params", None), False),
    "no params of a pair": (lambda ops: ops.__setitem__(2, no_params(ops[2].gate_data, "N2", 0, 1)), False),
    "no params of noise": (lambda ops: setattr(ops[2], "params", None), False),
    "params of its own": (lambda ops: setattr(ops[2], "params", {"prob": 0.2, "noise_channel": "f"}), True),
    "params changed in place": (lambda ops: ops[2].params.update(prob=0.3), True),
    "NumPy probability": (lambda ops: ops[2].params.update(prob=np.float64(0.3)), False),
    "another gate": (lambda ops: ops.__setitem__(1, CircuitInstruction(ops[1].gate_data, "CS", 0, 1, params={})), True),
    "gate id": (lambda ops: setattr(ops[1], "gate_id", ops[4].gate_id), True),
    "name": (lambda ops: setattr(ops[1], "name", "S"), True),
    "name of a decomposed gate": (lambda ops: setattr(ops[3], "name", "CS_INV"), False),
    "decomposed gate without params": (lambda ops: ops.__setitem__(3, CircuitInstruction(ops[3].gate_data, "CCZ")), False),
    "Pauli gate on a qudit": (lambda ops: ops.__setitem__(3, CircuitInstruction(ops[3].gate_data, "TPP", 0, params={
        "pauli": "Z0*Z1"})), False),
    "pair without a target": (lambda ops: ops.__setitem__(2, CircuitInstruction(ops[2].gate_data, "N2", 0, params={
        "prob": 0.1})), False),
    "weight of a rotation": (lambda ops: ops.__setitem__(slice(3, 4), [
        CircuitInstruction(ops[3].gate_data, "TPP", params={"pauli": "X0*Z1", **more})
        for more in ({"_weight": 5}, {}, {"_weight": 7}, {"_weight": 1})]), True),
    "NumPy weight": (lambda ops: ops.__setitem__(3, CircuitInstruction(ops[3].gate_data, "TPP", params={
        "pauli": "X0*Z1", "_weight": np.int64(5)})), False),
    "NumPy qudit": (lambda ops: setattr(ops[1], "qudit_index", np.int64(1)), False),
    "int subclass": (lambda ops: setattr(ops[1], "qudit_index", OtherInt(1)), False),
    "bool qudit": (lambda ops: setattr(ops[1], "qudit_index", True), False),
    "no qudit": (lambda ops: setattr(ops[1], "qudit_index", None), False),
    "outside": (lambda ops: setattr(ops[1], "qudit_index", 9), False),
    "huge": (lambda ops: setattr(ops[1], "qudit_index", 2 ** 70), False),
    "class": (lambda ops: ops.__setitem__(1, OtherInstruction(ops[1].gate_data, "T", 0, params={})), False),
    "params of the class": (lambda ops: delattr(ops[1], "params"), False),
    "expression": (lambda ops: ops[-1].params.update(expr="rec[-1] - rec[-2]"), True),
    "empty": (lambda ops: ops.clear(), True),
    "order": (lambda ops: ops.reverse(), None),
}


@pytest.mark.parametrize("edit", EDITS)
@pytest.mark.parametrize("d", [2, 3, 2147483629])
def test_edited_instructions_are_read_as_python_reads_them(edit, d, native):
    circuit = Circuit(3, d)
    circuit.add_gate("H", [0, 1])
    circuit.add_gate("T", 0)
    circuit.add_gate("N1", 0, prob=0.1, noise_channel="d")
    circuit.add_gate("CS", 0, 1)
    circuit.add_gate("H", 2)
    circuit.add_gate("M", [0, 1, 2])
    circuit.add_gate("DETECTOR", expr="rec[-1]")
    operations = circuit.operations
    del operations[0]
    change, read = EDITS[edit]
    change(operations)

    def parse(reader):
        try:
            return comparable(reader(circuit))
        except Exception as error:  # noqa: BLE001 - whatever Python raises is the answer
            return type(error), str(error)

    got = magic._parse_store(circuit, d, 3)
    assert read is None or (got is not None) == read
    want, whole = parse(python_parse), parse(magic._Sweep._parse)
    assert type(want) is type(whole)
    if type(want) is tuple:
        assert got is None and whole == want
    else:
        for name, value in want.items():
            assert_same(whole[name], value, name)


@pytest.mark.parametrize("error", [KeyboardInterrupt, MemoryError, RuntimeError, AttributeError, TypeError])
@pytest.mark.parametrize("field", ["params", "qudit_index", "name"])
def test_an_error_while_an_instruction_is_read(field, error, native, monkeypatch):
    """The extension leaves only a missing or unreadable attribute to Python."""
    circuit = Circuit(2, 3)
    circuit.add_gate("CS", 0, 1)
    operations = circuit.operations
    del operations[0].__dict__[field]

    def refuse(self):
        raise error("read")
    monkeypatch.setattr(CircuitInstruction, field, property(refuse), raising=False)
    with pytest.raises(error, match="read"):
        magic.model(circuit)
    if error in (AttributeError, TypeError):
        assert magic._parse_store(circuit, 3, 2) is None
    else:
        with pytest.raises(error, match="read"):
            magic._parse_store(circuit, 3, 2)


@pytest.mark.parametrize("d", PRIMES)
def test_a_model_is_the_same_from_the_store_and_from_the_instructions(d, native):
    rng = np.random.default_rng(d + 3)
    read = 0
    for seed in range(100):
        circuit = (from_stim(random_qubit_text(rng)) if d == 2
                   else noisy(random_circuit(d, seed), rng, kinds=("d", "f", "p", "d2"))[0])
        store = as_store(circuit)
        circuit.operations
        assert is_store(store.__dict__["operations"])
        models = [outcome(lambda: magic.model(c)) for c in (store, circuit)]
        if type(models[0]) is tuple:
            assert models[0] == models[1]
            continue
        read += 1
        for field in ("probability", "generator_ptr", "table_index", "f_ptr", "f_target", "f_value", "tau_ptr", "tau_axis",
                      "tau_value", "fault_gate", "fault_qudit", "fault_kind", "noise_instruction"):
            assert_same(getattr(models[1], field), getattr(models[0], field), field)
    assert read >= 10


# ------------------------------------------------------------------------------ the exported model
def without_the_extension(monkeypatch, call):
    """The result of `call` from the Python paths of sdim.magic."""
    with monkeypatch.context() as patch:
        patch.setattr(magic, "_native_stage", lambda name, *args: None)
        return outcome(call)


def outcome(call):
    """What a call returns, or the type and the text of its error."""
    try:
        return call()
    except (ValueError, TypeError) as error:
        return type(error), str(error)


def exported_models(d):
    rng = np.random.default_rng(d + 7)
    for seed in range(40 if d == 2 else 100):
        circuit = (from_stim(random_qubit_text(rng)) if d == 2
                   else noisy(random_circuit(d, seed), rng, kinds=("d", "t1", "t2", "f"))[0])
        try:
            yield magic.model(circuit)
        except magic.MagicCircuitError:
            continue


@pytest.mark.parametrize("d", PRIMES)
def test_the_export_is_the_one_of_python(d, native, monkeypatch):
    count = 0
    for made in exported_models(d):
        dem = made.to_dem()
        assert dem == without_the_extension(monkeypatch, made.to_dem)
        assert dem.sources == [made.source(m) for m in range(made.num_mechanisms)]
        text = str(dem)
        assert dem._native_body() is not None
        assert text == without_the_extension(monkeypatch, lambda: str(dem))
        assert magic.MagicDetectorErrorModel.from_text(text) == dem
        count += 1
    assert count >= 10


def example_dem(d: int = 5, **changes) -> magic.MagicDetectorErrorModel:
    arrays = dict(dimension=d, num_detectors=2, num_observables=1, num_gauge_columns=2, axis_sign=[1, -1, 2],
                  axis_phase=[0, 3, 1], img_ptr=[0, 2, 2, 3], img_target=[0, 2, 1], img_value=[1, 4, 2],
                  kappa_ptr=[0, 0, 1, 3], kappa_column=[1, 0, 1], kappa_value=[1, 1, 3],
                  probability=[0.1, 1e-17, 0.0, 1.0], generator_ptr=[0, 1, 3, 3, 4], table_index=[-1, -1, -1, -1],
                  tables=[], f_ptr=[0, 2, 2, 2, 3], f_target=[0, 2, 1], f_value=[1, 2, 3], tau_ptr=[0, 1, 1, 2, 2],
                  tau_axis=[2, 0], tau_value=[1, 4], sources=["a b", "", "N1@3:q0", "x"], axis_parent=[-1, 0, 1])
    arrays.update(changes)
    return magic.MagicDetectorErrorModel(**arrays)


@pytest.mark.parametrize("changes", [
    {}, {"sources": ["é", "a", "b", "c"]}, {"sources": [" a", "", "", ""]}, {"sources": ["a\nb", "", "", ""]},
    {"sources": ["a\x7f", "", "", ""]}, {"sources": ["a\tb", "", "", ""]}, {"detector_labels": ["", "é \""]},
    {"probability": [0.1, float("nan"), 0, 1]}, {"probability": [0.1, 1.5, 0, 1]}, {"probability": [-0.1, 1, 0, 1]},
    {"axis_sign": [1, 5, 2]}, {"axis_sign": [1, 3, 2]}, {"axis_sign": [1, 2]}, {"axis_phase": [0, 5, 1]},
    {"axis_phase": [0, 1]}, {"axis_parent": [0, 0, 1]}, {"axis_parent": [-1, 0, 0]}, {"axis_parent": [-1, 0]},
    {"axis_parent": [-2, 0, 1]}, {"axis_parent": None}, {"img_target": [2, 0, 1]}, {"img_target": [0, 0, 1]},
    {"img_target": [0, 3, 1]}, {"img_target": [-1, 2, 1]}, {"img_value": [0, 4, 2]}, {"img_value": [1, 5, 2]},
    {"img_value": [1, 4]}, {"img_ptr": [0, 2, 1, 3]}, {"img_ptr": [0, 2, 2]}, {"img_ptr": [1, 2, 2, 3]},
    {"img_ptr": [0, 2, 2, 4]}, {"img_ptr": []}, {"img_ptr": [0, 9, 2, 3]}, {"kappa_column": [2, 0, 1]},
    {"kappa_value": [1, 1, 7]}, {"generator_ptr": [0, 1, 3, 2, 4]}, {"generator_ptr": [0, 1, 3, 4]},
    {"generator_ptr": [0, 1, 3, 3, 5]}, {"table_index": [-1, -2, -1, -1]}, {"table_index": [-1, 0, -1, -1]},
    {"table_index": [-1]}, {"f_ptr": [0, 2, 2, 3]}, {"f_ptr": []}, {"tau_axis": [3, 0]}, {"tau_ptr": [0, 1, 1, 2, 3]},
    {"tau_value": [1, 0]}, {"f_target": [0, 2, 9]}, {"num_detectors": 1}, {"sources": ["a"]}, {"d": 4}, {"d": 3},
])
def test_a_model_made_by_hand_is_checked_and_written_alike(changes, native, monkeypatch):
    """The same model and text, or the same error, with and without the extension."""
    want = without_the_extension(monkeypatch, lambda: example_dem(**changes))
    got = outcome(lambda: example_dem(**changes))
    assert type(got) is type(want) and got == want
    if isinstance(got, magic.MagicDetectorErrorModel):
        assert outcome(lambda: str(got)) == without_the_extension(monkeypatch, lambda: str(got))


def test_the_text_follows_edits_of_the_arrays(native, monkeypatch):
    dem = example_dem()
    edits = [("f_target", dem.f_target - 3), ("tau_value", dem.tau_value.astype(np.int32)), ("sources", ("a",) * 4),
             ("probability", dem.probability.astype(np.float32)), ("axis_sign", np.array([1, -1, 3])),
             ("f_value", dem.f_value * 0.5), ("tau_axis", dem.tau_axis + 7), ("f_ptr", dem.f_ptr[:-1])]
    for name, value in edits:
        dem = example_dem()
        setattr(dem, name, value)
        with monkeypatch.context() as patch:
            patch.setattr(magic, "_native_stage", lambda name, *args: None)
            want = catch(lambda: str(dem))
        assert catch(lambda: str(dem)) == want, name


def catch(call):
    try:
        return call()
    except Exception as error:
        return type(error), str(error)


# ------------------------------------------------------------------------------ the compile in one call
def parts_of(circuit) -> dict:
    """Everything that a compile keeps: the model, its analysis, the sweep and the arrays of the sampler."""
    made = magic.model(circuit)
    sampler = magic.MagicSampler(made, seed=3)
    out = {f"model.{f.name}": getattr(made, f.name) for f in dataclasses.fields(made) if f.name not in ("analysis", "tables")}
    out["model.tables"] = [(t.probabilities, t.coefficients) for t in made.tables]
    for f in dataclasses.fields(made.analysis):
        if f.name != "_sweep":
            out[f"analysis.{f.name}"] = getattr(made.analysis, f.name)
    out["chains"] = tuple(made.analysis._chain_form)
    sweep = dict(vars(made.analysis._sweep))
    for name in ("written", "noise_rows", "merge_report"):
        sweep.pop(name)
    sweep["noise"] = np.array(sweep["noise"], dtype=np.int64).reshape(-1, 3)
    out["sweep"] = [sweep[name] for name in sorted(sweep)]
    out["arrays"] = tuple(sampler._arrays)
    out["shots"] = sampler.sample(70)
    return out


def both_ways(monkeypatch, make):
    """The parts, or the error, from the compile in one call and from the separate stages."""
    def run():
        try:
            return parts_of(make())
        except (magic.MagicCircuitError, ValueError, IndexError) as error:
            return type(error), str(error)
    got = run()
    stage = magic._native_stage
    with monkeypatch.context() as patch:
        patch.setattr(magic, "_native_stage",
                      lambda name, *args: None if name in ("magic_compile", "magic_sampler") else stage(name, *args))
        want = run()
    assert type(got) is type(want)
    if isinstance(want, tuple):
        assert got == want
        return False
    assert got.keys() == want.keys()
    for name in want:
        assert_same(got[name], want[name], name)
    return True


@pytest.mark.parametrize("d", PRIMES)
def test_the_compile_in_one_call_gives_the_same_parts(d, native, monkeypatch):
    rng = np.random.default_rng(d + 11)
    calls = []
    stage = magic._native_stage

    def counted(name, *args):
        result = stage(name, *args)
        if name == "magic_compile" and result is not None:
            calls.append("clash" if result.arrays()[1] else "left" if result.arrays()[2] is None else "done")
        return result
    monkeypatch.setattr(magic, "_native_stage", counted)
    done = 0
    for seed in range(60 if d == 2 else 240):
        if d == 2:
            text = random_qubit_text(rng)

            def make(text=text):
                return from_stim(text)
        else:
            base = noisy(random_circuit(d, seed), rng, kinds=("d", "f", "p", "t1", "d2", "t2")[:3 + seed % 4])[0]

            def make(base=base):
                return as_store(base)
        done += both_ways(monkeypatch, make)
    assert done >= 5
    assert calls.count("done") >= 5 and calls.count("left") + calls.count("clash") >= 5


@pytest.mark.parametrize("path", CIRCUITS, ids=lambda p: p.stem)
def test_the_compile_in_one_call_of_the_stored_circuits(path, native, monkeypatch):
    text = path.read_text(encoding="utf-8")
    both_ways(monkeypatch, lambda: from_stim(text))


@pytest.mark.parametrize("d", [2, 3, 5])
def test_the_compile_in_one_call_of_small_and_merged_circuits(d, native, monkeypatch):
    def empty():
        return Circuit(1, d)

    def only_noise():
        circuit = Circuit(2, d)
        circuit.add_gate("N1", [0, 1], prob=0.1, noise_channel="d")
        circuit.add_gate("M", [0, 1])
        circuit.add_gate("DETECTOR", expr="rec[0]")
        return circuit

    def certain():
        circuit = Circuit(2, d)
        circuit.add_gate("N1", [0, 1], prob=0.0, noise_channel="f")
        circuit.add_gate("N1", 0, prob=(d - 1) / d, noise_channel="f")
        circuit.add_gate("M", [0, 1])
        circuit.add_gate("DETECTOR", expr="rec[0] - rec[1]")
        return circuit

    def merged():
        circuit = Circuit(1, d)
        circuit.add_gate("T", 0)
        circuit.add_gate("H", 0)
        circuit.add_gate("T", 0)
        circuit.add_gate("T_INV", 0)
        circuit.add_gate("H_INV", 0)
        circuit.add_gate("N1", 0, prob=0.1, noise_channel="p")
        circuit.add_gate("T_INV", 0)
        circuit.add_gate("M", 0)
        circuit.add_gate("DETECTOR", expr="rec[0]")
        return circuit

    def random_target():
        circuit = Circuit(1, d)
        circuit.add_gate("H", 0)
        circuit.add_gate("M", 0)
        circuit.add_gate("DETECTOR", expr="rec[0]")
        return circuit

    assert [both_ways(monkeypatch, make) for make in (empty, only_noise, certain, merged, random_target)] == [
        True, True, True, True, False]


@pytest.mark.parametrize("name", ("color5_cultivation", "cultivation_d5"))
def test_the_cost_of_a_sampler_changes_no_row(name, monkeypatch):
    """The cost is a float sum that only sets the number of threads, so any cost gives the same rows."""
    monkeypatch.setattr(dem_module, "_thread_count", lambda: 4)
    circuit = from_stim(next(p for p in CIRCUITS if p.stem == name).read_text(encoding="utf-8"))
    shots = 20000

    def rows(cost=None, **options):
        sampler = magic.compile_sampler(circuit, seed=8)
        if cost is not None:
            sampler._arrays = sampler._arrays._replace(cost=cost)
            pieces.append(sampler._draws_in_pieces(shots, None))
        return sampler.sample(shots, **options)

    pieces: list = []
    with _backend._without_native():
        want = rows(threads=1)
    assert want[0].any()
    for got in (rows(), rows(threads=4), rows(cost=0.0), rows(cost=1e9)):
        np.testing.assert_array_equal(got[0], want[0])
        np.testing.assert_array_equal(got[1], want[1])
    assert pieces == [True, False]


def test_arrays_out_of_range_are_left_to_python(native, monkeypatch):
    big = 2 ** 62 + 1
    assert native.magic_chain_sums(3, np.array([big, 1]), np.array([-1, 0])) is None
    assert native.magic_chain_sums(3, np.array([-big, 1]), np.array([-1, 0])) is None
    np.testing.assert_array_equal(native.magic_chain_sums(3, np.array([2, 2]), np.array([-1, 0])), [2, 1])

    circuit = Circuit(1, 2)
    circuit.add_gate("H", 0)
    circuit.add_gate("T", 0)
    circuit.add_gate("N1", 0, prob=0.1, noise_channel="f")
    circuit.add_gate("T_INV", 0)
    circuit.add_gate("M_X", 0)
    circuit.add_gate("DETECTOR", expr="rec[-1]")
    calls = []
    stage = magic._native_stage

    def spy(name, *args):
        calls.append((name, args))
        return stage(name, *args)

    monkeypatch.setattr(magic, "_native_stage", spy)
    magic.to_dem(circuit)
    named = dict(calls)
    good = named["magic_check_model"]
    assert native.magic_check_model(*good)
    for d in (0, 1, -3, 2 ** 31):
        assert not native.magic_check_model(d, *good[1:])
    for modulus in (0, -8, 2 ** 62):
        assert not native.magic_check_model(*good[:3], modulus, *good[4:])
    args = list(named["magic_compile"])
    at = next(i for i, a in enumerate(args) if a is magic._PROBE_COUNT)
    assert native.magic_compile(*args).complete
    for count in (-1, 5, 1000):
        args[at] = np.full_like(magic._PROBE_COUNT, count)
        assert not native.magic_compile(*args).complete


def test_a_model_with_too_few_table_indices_raises(native):
    model = magic.model(noisy_memory(2, 3, 2))
    assert model.num_mechanisms
    model.table_index = model.table_index[:0]
    with pytest.raises(IndexError):
        magic.compile_sampler(model)


def test_a_signal_ends_the_compile(native, monkeypatch):
    """Ctrl+C has to end a long compile between two stages or inside the sweep, and the next one is whole."""
    circuit = noisy_memory(2, 15, 200)

    class Stop(Exception):
        pass

    def stop(_, frame):
        assert frame.f_code is test_a_signal_ends_the_compile.__code__
        raise Stop

    calls = []
    stage = magic._native_stage
    monkeypatch.setattr(magic, "_native_stage", lambda *args: calls.append(args) or stage(*args))
    magic._native_compile(circuit, True, True)
    name, *args = calls[0]
    assert name == "magic_compile"
    # Record the detector resolutions in a full compile, then replay them in the same order.
    resolve = args[4]  # resolve(expr) in magic._store_arguments
    answers = []

    def record(expr):
        answers.append(resolve(expr))
        return answers[-1]

    args[4] = record
    assert native.magic_compile(*args).complete
    assert answers
    # Queue Ctrl+C on the first call from inside the reader. Use only C iterators from there
    # through append, so a return to Python cannot run the handler in place of the native poll.
    pending = map(_thread.interrupt_main, [signal.SIGINT])
    replies = itertools.islice(itertools.chain(pending, answers), 1, None)
    args[4] = partial(next, replies)
    done = []
    old = signal.signal(signal.SIGINT, stop)
    try:
        with pytest.raises(Stop):
            collections.deque(map(done.append, itertools.starmap(native.magic_compile, [args])), maxlen=0)
    finally:
        signal.signal(signal.SIGINT, old)
    assert not done
    got = magic.compile_sampler(circuit, seed=1).sample(500)
    monkeypatch.setattr(magic, "_native_stage", lambda *args: None)
    want = magic.compile_sampler(circuit, seed=1).sample(500)
    assert all(np.array_equal(a, b) for a, b in zip(got, want))


@pytest.mark.skipif(not hasattr(signal, "setitimer"), reason="needs timers")
def test_a_signal_after_the_reader_ends_the_compile(native, monkeypatch):
    """The stages after the last answer to the reader look for Ctrl+C too."""
    circuit = noisy_memory(2, 15, 200)

    class Stop(Exception):
        pass

    def stop(*_):
        raise Stop

    calls = []
    stage = magic._native_stage
    monkeypatch.setattr(magic, "_native_stage", lambda *args: calls.append(args) or stage(*args))
    magic._native_compile(circuit, True, True)
    _, *args = calls[0]
    resolve = args[4]
    answers, times = [], []

    def record(expr):
        answers.append(resolve(expr))
        times.append(time.perf_counter())
        return answers[-1]

    args[4] = record
    assert native.magic_compile(*args).complete
    rest = time.perf_counter() - times[-1]
    old = signal.signal(signal.SIGALRM, stop)
    try:
        # The clock starts with the last answer. A slow or a lost timer has other tries.
        for share in (0.4, 0.3, 0.5, 0.2, 0.6, 0.4, 0.3, 0.5, 0.2, 0.6):
            started = map(signal.setitimer, [signal.ITIMER_REAL], [share * rest])
            last = map(operator.itemgetter(1), zip(started, answers[-1:]))
            args[4] = partial(next, itertools.chain(answers[:-1], last))
            done, stopped = [], False
            try:
                # No Python code runs between the end of the compile and `append`, so only the extension can stop it before.
                collections.deque(map(done.append, itertools.starmap(native.magic_compile, [args])), maxlen=0)
                time.sleep(rest)
            except Stop:
                stopped = True
            finally:
                signal.setitimer(signal.ITIMER_REAL, 0)
            if stopped and not done:
                break
        else:
            pytest.fail("no signal ended the compile before it was done")
    finally:
        signal.signal(signal.SIGALRM, old)


def _every_row(q: int) -> Circuit:
    """A circuit with a row of each kind that the circuit object has but loops."""
    c = Circuit(4, q)
    c.add_gate("I", 0)
    c.add_gate("H", [0, 1, 2])
    c.add_gate("MUL", 1, a=q - 1 if q > 2 else 1)
    c.add_gate("N1", 0, noise_channel="d", prob=0.01)
    c.add_gate("N1", 0, noise_channel="f", prob=0.0)
    c.add_gate("N1", 1, noise_channel="p", prob=0.02)
    c.add_gate("N2", 0, 1, prob=0.03)
    c.add_gate("T", [0, 2])
    c.add_gate("T_INV", 1)
    c.add_gate("CS", 0, 1)
    c.add_gate("CH", 1, 2) if q == 2 else c.add_gate("CS_INV", 1, 2)
    c.add_gate("CCZ", qudits=(2, 0, 1))
    c.add_gate("TPP", pauli="X0*Z1")
    c.add_gate("SPP_INV", pauli="Z1*Z2")
    c.add_gate("M", [0, 1])
    c.add_gate("M_X", 2)
    c.add_gate("FEEDBACK", 3, rec=-2, pauli="X")
    c.add_gate("FEEDBACK", 3, rec=0, pauli="Y")
    c.add_gate("RESET", 0)
    c.add_gate("TICK")
    c.add_gate("DETECTOR", expr="rec[-1] + rec[-2]")
    c.add_gate("DETECTOR", expr="rec[-1]-rec[-1]")
    c.add_gate("DETECTOR", expr="rec[0]+2*rec[1]")
    c.add_gate("LOGICAL_OBSERVABLE", expr="3*rec[-3] - rec[-2]")
    c.add_gate("OUTPUT_QUBITS", qudits=(3, 1), name="out")
    return c


LOOPS = """
R 0 1 2
REPEAT 3 {
    T 0
    MR 1 2
    CX 0 1
    REPEAT 2 {
        X_ERROR(0.1) 1
        CS 0 1
        MR 1
        DETECTOR rec[-1] rec[-2]
    }
    DEPOLARIZE2(0.01) 0 2
    TICK
    CX rec[-1] 2
}
M 0 1
DETECTOR rec[-1] rec[-3]
OBSERVABLE_INCLUDE(0) rec[-2]
"""


@pytest.mark.parametrize("d", [2, 3, 5, 7, 65537, 2147483629])
def test_the_circuit_object_reads_like_the_store(native, d):
    """What magic_store makes of the object that a circuit keeps are the arrays that it makes of the store."""
    from sdim._circuit_core import held_core

    plain = Circuit(2, d)
    plain.add_gate("T", 0)
    labels = plain + plain
    labels.add_gate("M", 0)
    labels.add_gate("DETECTOR", expr="rec[-1]", label="a")
    circuits = [_every_row(d), from_stim(LOOPS, d), noisy_memory(d, 3, 3), noisy_memory(d, 3, 2, False), plain, Circuit(3, d), labels]
    held = 0
    for circuit in circuits:
        held += held_core(circuit) is not None
        if circuit is circuits[1]:
            assert held == 2 and is_store(circuit.__dict__["operations"])
        n = circuit.num_qudits
        got, want = (native.magic_store(*magic._store_arguments(circuit, d, n, whole)) for whole in (True, False))
        assert want is not None and len(got) == len(want)
        for a, b in zip(got, want):
            if isinstance(b, np.ndarray):
                assert a.dtype == b.dtype and np.array_equal(a, b)
            else:
                assert type(a) is type(b) and a == b


@pytest.mark.parametrize("d", [2, 3, 5, 7, 65537, 2147483629])
def test_channels_with_a_table_read_like_python(native, monkeypatch, d):
    """The store leaves a channel of class keys and a probability that is an int to Python, and the object doesn't."""
    circuit = Circuit(4, d)
    circuit.add_gate("H", [0, 1])
    circuit.add_gate("CNOT", 0, 2)
    for table in ({"X*": 0.1}, {"Z*": 0.02}):
        circuit.add_gate("N1", 1, pauli_probs=table)
    circuit.add_gate("N2", 0, 2, pauli_probs={"X*,I": 0.03})
    circuit.add_gate("N1", 3, noise_channel="d", prob=0)
    circuit.add_gate("T", 3)
    circuit.add_gate("CNOT_INV", 0, 2)
    circuit.add_gate("H_INV", [0, 1])
    circuit.add_gate("M", [0, 1, 2, 3])
    for k in range(1, 5):
        circuit.add_gate("DETECTOR", expr=f"rec[-{k}]")
    assert magic._native_compile(circuit, True, True) is not None
    got = magic.compile_sampler(circuit, seed=2)
    rows = got.sample(3000)
    monkeypatch.setattr(magic, "_native_stage", lambda *args: None)
    want = magic.compile_sampler(circuit, seed=2)
    assert np.array_equal(got._model.probability, want._model.probability)
    assert got._model.num_rows == want._model.num_rows and rows[0].any()
    assert all(np.array_equal(a, b) for a, b in zip(rows, want.sample(3000)))


def _with_tables(rng, q: int, bad: int | None = None) -> Circuit:
    """A random circuit with a T gate and its inverse on some qudits and noise of every kind. Gate `bad` has no split."""
    def pauli(width):
        while True:
            x = rng.integers(0, min(q, 4), 2 * width)
            if x.any():
                return tuple(x.tolist())

    def table(width):
        return {pauli(width): float(rng.choice([0.01, 0.002])) for _ in range(rng.integers(1, 5))}

    shared = [table(1), table(2)]
    wide = np.zeros(q**4 if q < 6 else 0)
    if len(wide):
        wide[rng.integers(1, len(wide), 6)] = 0.01
        wide[0] = 1 - wide[1:].sum()
    c, open_, count = Circuit(4, q), [], 0
    c.add_gate("H", [0, 1])
    for _ in range(int(rng.integers(3, 14))):
        a, b = rng.choice(4, 2, replace=False).tolist()
        kind = int(rng.integers(9))
        if count == bad:
            c.add_gate("N1", a, pauli_probs={"X*": 0.03, "Z*": 0.01})
        elif kind == 0:
            c.add_gate("T", a)
            open_.append(a)
        elif kind == 1:
            c.add_gate("N1", a, pauli_probs=shared[0] if rng.random() < 0.5 else table(1))
        elif kind == 2:
            c.add_gate("N2", a, b, pauli_probs=shared[1] if rng.random() < 0.5 else table(2))
        elif kind == 3 and len(wide):
            c.add_gate("N2", a, b, prob_dist=wide)
        elif kind == 4:
            c.add_gate("N1", a, noise_channel=str(rng.choice(["d", "f", "p"])), prob=0.02)
        elif kind == 5:
            c.add_gate("N1", a, pauli_probs={"X*": 0.03})
        elif kind == 6:
            c.add_gate("N2", a, b, prob=0.03)
        elif not open_:
            c.add_gate("CNOT", 2, 3)
        else:
            c.add_gate("N1", b, pauli_probs={(0, 1): 0.0})
        count += 1
    for a in reversed(open_):
        c.add_gate("T_INV", a)
    c.add_gate("M", [0, 1, 2, 3])
    c.add_gate("H_INV", [0, 1])
    c.add_gate("DETECTOR", expr="rec[-1]")
    c.add_gate("DETECTOR", expr="rec[-2]")
    return c


@pytest.mark.parametrize("d", PRIMES)
def test_noise_tables_compile_in_one_call(d, native, monkeypatch):
    """Tables of Pauli keys and a `prob_dist` give the model and the rows of the Python code, and bad ones its errors."""
    done = 0
    for seed in range(40):
        def make(bad=None, seed=seed):
            return _with_tables(np.random.default_rng([d, seed]), d, bad)
        done += both_ways(monkeypatch, make)
        both_ways(monkeypatch, lambda make=make: make(bad=2))
        assert magic._native_compile(make(), True, True) is not None
        assert magic._native_compile(make(bad=2), True, True) is None
        with pytest.raises(ValueError, match="N1@"):
            magic.model(make(bad=2))
    assert done >= 20


@pytest.mark.parametrize("d", [2, 3, 5, 7])
@pytest.mark.parametrize("kind", ["array", "list", "with classes", "empty"])
def test_a_circuit_whose_only_tables_are_of_one_kind(d, kind, native, monkeypatch):
    """No gate with a `prob_dist` or an empty table is read as one without a table when no other gate has a table."""
    dist = np.zeros(d**4)
    dist[[1, 5, 9, 14]] = 0.01
    dist[0] = 1 - dist[1:].sum()

    def make():
        c = Circuit(3, d)
        c.add_gate("H", [0, 1])
        c.add_gate("T", 0)
        c.add_gate("N1", 1, noise_channel="d", prob=0.01)
        for a, b in ((0, 1), (2, 1), (1, 2)):
            if kind == "empty":
                c.add_gate("N1", a, pauli_probs={})
            else:
                c.add_gate("N2", a, b, prob_dist=dist.tolist() if kind == "list" else dist)
            if kind == "with classes":
                c.add_gate("N1", a, pauli_probs={"X*": 0.01})
        c.add_gate("N2", 0, 2, prob=0.02)
        c.add_gate("T_INV", 0)
        c.add_gate("H_INV", [0, 1])
        c.add_gate("M", [0, 1, 2])
        for k in range(1, 4):
            c.add_gate("DETECTOR", expr=f"rec[-{k}]")
        return c
    assert both_ways(monkeypatch, make)
    got = magic.model(make())
    assert magic._native_compile(make(), True, True) is not None
    with _backend._without_native():
        want = magic.model(make())
    assert got.table_index.tolist() == want.table_index.tolist()
    assert len(got.tables) == len(want.tables) == (kind != "empty")
    assert got.generator_ptr.tolist() == want.generator_ptr.tolist() and got.probability.tolist() == want.probability.tolist()
    # A circuit whose operations were read from outside takes another way to the same parts.
    opened = make()
    assert len(opened.operations) > 0
    first, second = parts_of(make()), parts_of(opened)
    for name in first:
        assert_same(first[name], second[name], name)


@pytest.mark.parametrize("d", PRIMES)
def test_a_round_of_the_merge_pass_is_the_same_in_the_extension(d, native, monkeypatch):
    """`magic_round` gives the arrays that `_sweep_round` reads from its sweep, also after gates have merged."""
    sweep_round, stage, seen = _magic_merge._sweep_round, magic._native_stage, collections.Counter()

    def both(*args, **kwargs):
        got = sweep_round(*args, **kwargs)
        with monkeypatch.context() as patch:
            patch.setattr(magic, "_native_stage", lambda name, *a: None if name == "magic_round" else stage(name, *a))
            want = sweep_round(*args, **kwargs)
        for name in want._fields:
            if name != "anti":      # a round that `_needed` reads never comes from the extension
                assert_same(getattr(got, name), getattr(want, name), name)
        seen[want.any_anti] += 1
        return got
    monkeypatch.setattr(_magic_merge, "_sweep_round", both)
    rng = np.random.default_rng(d)
    for seed in range(60):
        base = from_stim(random_qubit_text(rng)) if d == 2 else noisy(random_circuit(d, seed), rng, kinds=("d", "f", "p", "d2"))[0]
        try:
            magic.model(base)
        except (magic.MagicCircuitError, ValueError):
            pass
    assert seen[True] >= 10


def test_a_changed_circuit_is_read_again(native):
    """The object that a circuit keeps goes with its first call, not with a later change."""
    circuit = noisy_memory(2, 3, 2)
    before = magic.model(circuit)
    circuit.add_gate("N1", 0, noise_channel="f", prob=0.25)
    circuit.add_gate("M", 0)
    circuit.add_gate("DETECTOR", expr="rec[-1]")
    fresh = noisy_memory(2, 3, 2)
    for o in circuit.operations[-3:]:
        fresh.add_gate(o.gate_name, *(q for q in (o.qudit_index,) if q is not None), **(o.params or {}))
    copy = Circuit(circuit.num_qudits, 2)
    copy.operations.extend(circuit.operations)
    try:
        want = magic.model(copy).num_mechanisms
    except magic.MagicCircuitError as error:
        with pytest.raises(magic.MagicCircuitError) as got:
            magic.model(circuit)
        assert got.value.code == error.code
    else:
        assert magic.model(circuit).num_mechanisms == want != before.num_mechanisms


def test_a_circuit_joined_after_a_sampler_gives_the_rows_of_the_new_circuit(native):
    """One more round of a loop leaves the number of rows as it is, so a sampler must not take the circuit from before."""
    head = "RX 0\nT 0\n"
    part = "X_ERROR(0.02) 0\nZ_ERROR(0.01) 0\nR 1\nX_ERROR(0.1) 1\nCX 1 2\nM 1\nDETECTOR rec[-1]\n"
    tail = "T_DAG 0\nMX 0\nDETECTOR rec[-1]\nM 2\nOBSERVABLE_INCLUDE(0) rec[-1]\n"

    def same(circuit, text):
        got, want = [magic.compile_sampler(c, seed=5).sample(64) for c in (circuit, from_stim(text))]
        for a, b in zip(got, want, strict=True):
            np.testing.assert_array_equal(a, b)
        assert text.count("DETECTOR") == want[0].shape[1]
    for first in (2, 9, 40):
        circuit, rounds = from_stim(head) + from_stim(part) * first, first
        for more in (0, 1, 1, 3):
            if more:
                circuit += from_stim(part) * more
            rounds += more
            same(circuit, head + part * rounds)
            same(circuit + from_stim(tail), head + part * rounds + tail)
        circuit += from_stim(tail)
        same(circuit, head + part * rounds + tail)


def _rows_or_error(make, circuit, **options):
    try:
        sampler = make(circuit, seed=3, **options)
    except (magic.MagicCircuitError, ValueError) as error:
        return type(error), str(error)
    return type(sampler).__name__, *sampler.sample(300), *sampler.sample(1)


@pytest.mark.parametrize("path", CIRCUITS, ids=lambda path: path.stem)
def test_the_state_option_changes_only_circuits_that_need_states(path, native, monkeypatch):
    """`_state=True` compiles once too, and gives the same rows and errors where the T gates commute."""
    calls, stage = [], magic._native_stage

    def counted(name, *args):
        calls.append(name)
        return stage(name, *args)

    circuit = from_stim(path.read_text())
    monkeypatch.setattr(magic, "_native_stage", counted)
    plain = _rows_or_error(magic.compile_sampler, circuit)
    assert calls.count("magic_compile") == 1
    calls.clear()
    states = _rows_or_error(magic.compile_sampler, circuit, _state=True)
    assert calls.count("magic_compile") == 1
    if states[0] == "StateSampler":
        assert plain[0] is magic.MagicCircuitError
        return
    assert len(plain) == len(states) and plain[0] == states[0]
    assert all(map(np.array_equal, plain[1:], states[1:]))


@pytest.mark.parametrize("blocks", [1, 2, 63, 64, 65, 200])
def test_the_first_call_makes_the_states_of_its_blocks(blocks, native, monkeypatch):
    """Short and long calls both use the compiler, also with a carry from an earlier block."""
    text = "RX 0\nX_ERROR(0.1) 0\nT 0\nX_ERROR(0.1) 0\nT_DAG 0\nMX 0\nDETECTOR rec[-1]\n"
    model, drawn = magic.model(from_stim(text)), []
    call = magic.MagicSampler._first_call

    def counted(self, shots, threads):
        rows = call(self, shots, threads)
        drawn.append((shots, rows is not None))
        return rows

    monkeypatch.setattr(magic.MagicSampler, "_first_call", counted)
    monkeypatch.setattr(magic, "_LANE_BUILD", (np.inf, 0.0, 0.0))       # no plan takes over
    for start in ((), (0,), (100,), (256,)):
        first, plain = magic.compile_sampler(from_stim(text), seed=9), magic.MagicSampler(model, seed=9)
        drawn.clear()
        for shots in start + (256 * blocks, 256 * blocks - 7):
            got, want = first.sample(shots, threads=1), plain.sample(shots, threads=1)
            assert all(map(np.array_equal, got, want))
        if start != (0,):    # an empty call may have read the arrays
            assert (256 * blocks, True) in drawn


def test_the_call_of_a_compiled_circuit_refuses_too_many_blocks(native):
    sampler = magic.compile_sampler(from_stim("RX 0\nT 0\nX_ERROR(0.1) 0\nT_DAG 0\nMX 0\nDETECTOR rec[-1]\n"), seed=1)
    sampler.sample(1)                               # which gives the extension its tables
    compiled = sampler._compiled
    assert compiled.held.call(1, 3, 64, 64 * 256, None, 0, 1, _backend.native_isa()) is not None
    assert compiled.held.call(1, 3, 65, 64 * 256 + 1, None, 0, 1, _backend.native_isa()) is not None
    with pytest.raises(ValueError, match="do not cover"):
        compiled.held.call(1, 3, 65, 65 * 256 + 1, None, 0, 1, _backend.native_isa())
    with pytest.raises(ValueError, match="wrong sizes"):
        compiled.held.call(1, 3, 65, 65 * 256, None, 257, 1, _backend.native_isa())
    with pytest.raises(ValueError, match="rows too large"):
        compiled.held.call(1, 3, 1 << 55, (1 << 63) - 1, None, 0, 8, _backend.native_isa())
    for blocks in (-1, 65, 1 << 40):
        with pytest.raises(ValueError, match="too many blocks"):
            compiled.held.call(1, 3, blocks, 256, None, 0, 1, _backend.native_isa())
