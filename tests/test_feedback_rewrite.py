"""
sdim._feedback_rewrite: circuits with FEEDBACK for the frame sampler, the detectors and the error
model.  Exact laws come from the statevector, which applies FEEDBACK itself.
"""

import collections
import random
import re

import numpy as np
import pytest

from sdim import Circuit, Program, _backend
from sdim.dem import DetectorErrorModel
from sdim.stim_io import from_stim
from sdim._feedback_rewrite import (_REFERENCE_STATE, FeedbackProgram, _rewrite_store, detector_error_model,
                                    rewrite)
from tests import _statevector
from tests.test_phase_space_feedback import deferred

@pytest.mark.parametrize("names", [("SDIM_FRAME_EVENTS",), ("SDIM_RECORD_FILLS",), ("SDIM_FRAME_EVENTS", "SDIM_RECORD_FILLS")])
@pytest.mark.parametrize("q", (2, 3))
def test_the_streams_leave_the_one_reference_shot(q, names, monkeypatch):
    """Rows and shot are those of the default stream, so the state of `random` moves no row."""
    c = corrected_memory(q)
    calls = []
    for on in ("0", "1"):
        for name in names:
            monkeypatch.setenv(name, on)
        for seed in (1, 2):
            fed = FeedbackProgram(c)
            random.seed(seed)
            state = random.getstate()
            np.random.seed(5)
            out = []
            for shots in (1, 20, 600):
                out += [fed.sample_measurements(shots), *fed.sample_detectors(shots), *fed.iter_measurements(shots)]
            assert random.getstate() == state and fed._program.kept
            calls.append((out, [[r.measurement_value for rounds in qudit for r in rounds] for qudit in fed.measurement_results]))
    for out, shot in calls[1:]:
        assert shot == calls[0][1] and all(map(np.array_equal, out, calls[0][0]))


GATES = ("H", "H_INV", "P", "X", "Z", "CNOT", "CZ", "SWAP")
PAULIS = (("CNOT", "X"), ("CNOT_INV", "X_INV"), ("CZ", "Z"), ("CZ_INV", "Z_INV"))


def random_circuit(rng, q, n, noise=False):
    """Gates, M, M_X, RESET and feedback in every form, on few qudits so that they collide."""
    c = Circuit(n, q)
    records = 0
    while records < 3 or len(c.operations) < 14:
        kind = rng.random()
        a, b = rng.sample(range(n), 2)
        if kind < 0.45:
            name = rng.choice(GATES)
            c.add_gate(name, a, b) if name in ("CNOT", "CZ", "SWAP") else c.add_gate(name, a - n if kind < 0.05 else a)
        elif kind < 0.6 and records < 4:
            c.add_gate(rng.choice(("M", "M", "M_X")), a)
            records += 1
            if rng.random() < 0.4:                  # the feedback reset and its near misses
                for _ in range(rng.randrange(1, 3)):
                    c.add_gate(rng.choice(("CNOT_INV", "CNOT", "CZ")), "rec[-1]", a)
        elif kind < 0.65:
            c.add_gate("RESET", a)
        elif kind < 0.72 and noise:
            c.add_gate("N1", a, noise_channel=rng.choice("dfp"), prob=0.2)
        elif records:
            gate = rng.choice([g for g, _ in PAULIS])
            c.add_gate(gate, f"rec[-{rng.randrange(1, records + 1)}]", a)
    c.add_gate("M", list(range(n)))
    return c


def assert_same_law(expected, found):
    for key in set(expected) | set(found):
        assert abs(expected.get(key, 0) - found.get(key, 0)) < 1e-9, key


@pytest.mark.parametrize("q,n,count", [(2, 3, 300), (3, 2, 300), (5, 2, 60)])
@pytest.mark.parametrize("noise", (False, True))
def test_law_of_the_rewritten_circuit(q, n, count, noise):
    rng = random.Random(7 * q + noise)
    spares = resets = done = 0
    while done < count:
        c = random_circuit(rng, q, n, noise)
        rewritten = rewrite(c)
        if rewritten.circuit.num_qudits > n + 2 or sum(o.name in ("N1", "N2") for o in c.operations) > (1 if q == 5 else 2):
            continue
        done += 1
        spares += rewritten.circuit.num_qudits > n
        resets += not rewritten.kept.all()
        assert not any(o.name == "FEEDBACK" for o in rewritten.circuit.operations)
        assert_same_law(_statevector.record_law(c), _statevector.record_law(rewritten.circuit))
    assert spares > count // 4 and resets > count // 10


@pytest.mark.parametrize("q", (2, 3, 5))
@pytest.mark.parametrize("method", ("frame", "phase_space", "tableau"))
def test_samples_follow_the_law(q, method):
    if method == "phase_space" and q == 2:
        pytest.skip("odd q only")
    rng = random.Random(q)
    np.random.seed(q)
    random.seed(q)
    for _ in range(8):
        c = random_circuit(rng, q, 2 if q > 2 else 3)
        law = _statevector.record_law(c)
        resets = sum(o.name == "RESET" for o in c.operations)
        shots = 300 if method == "tableau" else 20000
        options = {} if method == "frame" else {"method": method}
        rows = FeedbackProgram(c).sample_measurements(shots, **options)
        columns = [k for k, o in enumerate(o for o in c.operations if o.name in ("M", "M_X", "RESET"))
                   if o.name != "RESET"]
        assert rows.shape == (shots, len(columns) + resets)
        found = collections.Counter(map(tuple, rows[:, columns].tolist()))
        assert set(found) <= set(law)
        for key, p in law.items():
            assert abs(found[key] / shots - p) < 6 * (max(p * (1 - p), 0) / shots) ** 0.5 + 2 / shots, (key, p)


def surface_like(q, rounds, correct):
    """Two parity checks on three data qudits, their ancillas reset by feedback, with noise."""
    c = Circuit(5, q)
    for k in range(rounds):
        c.add_gate("N1", [0, 1, 2], noise_channel="f", prob=0.1)
        for data, ancilla in ((0, 3), (1, 4)):
            c.add_gate("CNOT", data, ancilla)
            c.add_gate("CNOT_INV", data + 1, ancilla)
        c.add_gate("M", [3, 4])
        if correct:
            c.add_gate("CNOT_INV", "rec[-2]", 3)
            c.add_gate("CNOT_INV", "rec[-1]", 4)
        else:
            c.add_gate("RESET", [3, 4])
        for i in (2, 1):
            back = "" if k == 0 else f" - rec[-{i + 2}]"
            c.add_gate("DETECTOR", expr=f"rec[-{i}]{back}")
    c.add_gate("M", [0, 1, 2])
    c.add_gate("LOGICAL_OBSERVABLE", expr="rec[-1]")
    return c


def mechanisms(model):
    return [(round(m.probability, 12), m.generators, m.source) for m in model.mechanisms]


@pytest.mark.parametrize("q", (2, 3, 5))
def test_feedback_resets_give_the_model_of_resets(q):
    """The ancillas are back in |0>, so the model is that of the circuit that resets them."""
    with_feedback, with_reset = surface_like(q, 3, True), surface_like(q, 3, False)
    rewritten = rewrite(with_feedback)
    assert rewritten.circuit.num_qudits == 5
    found = detector_error_model(with_feedback)
    expected = DetectorErrorModel.from_circuit(with_reset)
    assert found.num_detectors == expected.num_detectors
    assert [(m[0], m[1]) for m in mechanisms(found)] == [(m[0], m[1]) for m in mechanisms(expected)]
    for method in ("frame", "dem"):
        detectors, observables = FeedbackProgram(with_feedback).sample_detectors(4000, method=method)
        other = Program(with_reset).sample_detectors(4000, method=method)
        assert np.allclose((detectors != 0).mean(axis=0), (other[0] != 0).mean(axis=0), atol=0.05)
        assert observables.shape == other[1].shape


@pytest.mark.parametrize("q", (2, 3, 5))
def test_a_correction_by_feedback(q):
    """A Z check measured into the frame of a Bell pair: the detector is random without the feedback."""
    c = Circuit(2, q)
    c.add_gate("H", 0)
    c.add_gate("CNOT", 0, 1)
    c.add_gate("M", 0)
    c.add_gate("H", 0)
    c.add_gate("CNOT_INV", "rec[-1]", 1)
    c.add_gate("N1", 1, noise_channel="f", prob=0.25)
    c.add_gate("M", 1)
    c.add_gate("DETECTOR", expr="rec[-1]")
    exact = _statevector.detector_law(c)
    assert np.allclose(exact, _statevector.detector_law(rewrite(c).circuit))
    detectors, _ = FeedbackProgram(c).sample_detectors(20000)
    assert abs((detectors[:, 0] != 0).mean() - 0.25) < 0.02
    (mechanism,) = detector_error_model(c).mechanisms
    assert mechanism.source == "N1[f]@5:q1"


def spare_circuit(q, feedback):
    """Records that are always 0, read after their qudit is touched, so spares are used and reused."""
    c = Circuit(3, q)
    c.add_gate("H", 2)
    for k in range(2):
        c.add_gate("M", 0)
        c.add_gate("M_X", 1)
        c.add_gate("H", 0)
        c.add_gate("H_INV", 0)
        if feedback:
            c.add_gate("CNOT", "rec[-2]", -1)
            c.add_gate("CZ", "rec[-2]", 1)
        else:
            c.add_gate("TICK")
            c.add_gate("TICK")
        c.add_gate("H", 1)
        c.add_gate("RESET", 1)
        c.add_gate("N1", -1, noise_channel="f", prob=0.0)
        c.add_gate("N1", 2, noise_channel="p", prob=0.1)
        c.add_gate("DETECTOR", expr="rec[-2]")
    c.add_gate("H_INV", 2)
    c.add_gate("M", [0, 2])
    c.add_gate("DETECTOR", expr="rec[-1]")
    c.add_gate("LOGICAL_OBSERVABLE", expr="rec[-2]")
    return c


@pytest.mark.parametrize("q", (2, 3, 5))
def test_no_spare_qudit_shows(q):
    c, plain = spare_circuit(q, True), spare_circuit(q, False)
    assert rewrite(c).circuit.num_qudits > 3
    fed, other = FeedbackProgram(c), Program(plain)
    assert (fed.num_qudits, fed.dimension, fed.circuits) == (3, q, [c])
    public = {name for name in dir(fed) if not name.startswith("_")}
    assert public == {"circuits", "num_qudits", "dimension", "sample_measurements", "iter_measurements",
                      "sample_detectors", "iter_detectors", "measurement_results", "stabilizer_tableau"}

    def tableau(program):
        t = program.stabilizer_tableau
        return (t.num_qudits, t.dimension, t.x_block.tolist(), t.z_block.tolist(), t.phase_vector.tolist())

    def results(program):
        return [[(r.qudit_index, r.deterministic, r.measurement_value) for rounds in qudit for r in rounds[:1]]
                for qudit in program.measurement_results]

    assert tableau(fed) == tableau(other)
    assert [len(r) for r in fed.measurement_results] == [0, 0, 0]
    for method in ("frame", "tableau"):
        random.seed(11)
        found = fed.sample_measurements(50, method=method)
        random.seed(11)
        expected = other.sample_measurements(50, method=method)
        assert found.shape == expected.shape
        for column in range(found.shape[1]):
            assert set(found[:, column]) <= set(range(q))
        # M, M_X, RESET twice, then M 0 and M 2: the Z records of qudit 0 are always 0.
        assert not found[:, [0, 3]].any() and not expected[:, [0, 3]].any()
    random.seed(12)
    fed.sample_measurements(3)
    random.setstate(_REFERENCE_STATE)
    other.sample_measurements(3)
    assert tableau(fed) == tableau(other)
    assert results(fed) == results(other)
    random.seed(13)
    one = np.concatenate(list(fed.iter_measurements(9, chunk_size=4)))
    assert one.shape == (9, 8)
    for bad in (dict(shots=-1), dict(shots=1, chunk_size=0), dict(shots=1, dtype=float)):
        with pytest.raises((ValueError, TypeError)) as expected:
            other.sample_measurements(**bad)
        with pytest.raises(type(expected.value)) as found:
            fed.sample_measurements(**bad)
        assert str(found.value) == str(expected.value)
    if q == 2:
        packed = fed.sample_measurements(5, bit_packed=True)
        assert packed.shape == other.sample_measurements(5, bit_packed=True).shape
    else:
        with pytest.raises(ValueError) as expected:
            other.sample_measurements(5, bit_packed=True)
        with pytest.raises(ValueError) as found:
            fed.sample_measurements(5, bit_packed=True)
        assert str(found.value) == str(expected.value)
    found, expected = fed.sample_detectors(7), other.sample_detectors(7)
    assert [a.shape for a in found] == [a.shape for a in expected]
    model, reference = detector_error_model(c), DetectorErrorModel.from_circuit(rewrite(c).stripped)
    for name in ("dimension", "num_detectors", "num_observables", "detector_labels", "observable_labels",
                 "approximate"):
        assert getattr(model, name) == getattr(reference, name), name
    assert mechanisms(model) == mechanisms(reference)


@pytest.mark.parametrize("q", (2, 3))
def test_records_alive_at_once_set_the_spares(q):
    c = Circuit(6, q)
    for k in range(4):
        c.add_gate("M", [0, 1, 2])
        c.add_gate("H", [0, 1, 2])
        for i in range(3):
            c.add_gate("CNOT", f"rec[-{3 - i}]", 3 + i)
    assert rewrite(c).circuit.num_qudits == 9


def test_messages():
    """Each entry point refuses a record that is not there, with sdim.magic's message."""
    c = Circuit(2, 3)
    c.add_gate("M", 0)
    c.add_gate("CNOT", "rec[-3]", 1)
    for build in (FeedbackProgram, detector_error_model, rewrite):
        with pytest.raises(ValueError, match=r"refers to rec\[-3\], but only 1 measurement"):
            build(c)
    c = Circuit(2, 3)
    c.add_gate("M", 0)
    c.add_gate("CNOT", "rec[-1]", 1)
    c.add_gate("DETECTOR", expr="rec[-2]")
    stripped = rewrite(c).stripped
    with pytest.raises(ValueError) as expected:
        Program(stripped).sample_detectors(1)
    with pytest.raises(ValueError) as found:
        FeedbackProgram(c).sample_detectors(1)
    assert str(found.value) == str(expected.value)


@pytest.mark.parametrize("q", (2, 3, 5, 7, 65537, 2147483629))
def test_the_reference_shot_is_the_shot_of_the_rewritten_circuit(q):
    """measurement_results runs the feedback on the tableau itself, and draws what the sampler drew."""
    rng = random.Random(q)
    for trial in range(40):
        c = random_circuit(rng, q, 2 if q > 2 else 3)
        fed = FeedbackProgram(c)
        random.seed(trial)
        row = fed.sample_measurements(1, method="tableau")[0].tolist()
        rounds = collections.Counter()
        found = []
        results = fed.measurement_results
        for o in c.operations:
            if o.name in ("M", "M_X", "RESET"):
                a = o.qudit_index % c.num_qudits
                found.append(results[a][rounds[a]][0].measurement_value)
                rounds[a] += 1
        assert found == row and [len(r) for r in results] == [rounds[a] for a in range(c.num_qudits)]


def corrected_memory(q, rounds=3):
    """
    Three data qudits, two Z checks whose records move data by X, and an X-basis ancilla whose record
    moves it back by Z.  Without noise every record is 0, so every detector is deterministic.
    """
    c = Circuit(6, q)
    c.add_gate("H", 5)
    for k in range(rounds):
        c.add_gate("N1", [0, 1, 2], noise_channel="d", prob=0.02)
        for data, ancilla in ((0, 3), (1, 4)):
            c.add_gate("CNOT", data, ancilla)
            c.add_gate("CNOT_INV", data + 1, ancilla)
        c.add_gate("N1", [3, 4], noise_channel="f", prob=0.01)
        c.add_gate("M", [3, 4])
        c.add_gate("CNOT_INV", "rec[-2]", 3)
        c.add_gate("CNOT_INV", "rec[-1]", 4)
        c.add_gate("CNOT", "rec[-1]", 2)
        c.add_gate("N1", 5, noise_channel="p", prob=0.03)
        c.add_gate("M_X", 5)
        c.add_gate("CZ_INV", "rec[-1]", 5)
        c.add_gate("CZ", "rec[-3]", 0)
        c.add_gate("DETECTOR", expr="rec[-1]")
        for i in (2, 3):
            c.add_gate("DETECTOR", expr=f"rec[-{i}]" + ("" if k == 0 else f" - rec[-{i + 3}]"))
    c.add_gate("M", [0, 1, 2])
    c.add_gate("LOGICAL_OBSERVABLE", expr="rec[-3]")
    return c


@pytest.mark.parametrize("q", (2, 3, 5, 65537, 2147483629))
def test_model_of_the_deferred_form(q):
    """The model is, mechanism for mechanism, that of a circuit deferred by other code (copies before M)."""
    c = corrected_memory(q)
    found = detector_error_model(c)
    expected = DetectorErrorModel.from_circuit(deferred(c))
    assert rewrite(c).circuit.num_qudits > 6
    def lines(model):
        return sorted((round(m.probability, 12), str([sorted(g.items()) for g in m.generators]))
                      for m in model.mechanisms)
    assert lines(found) == lines(expected) and len(found.mechanisms) > 10


def stim_text(c):
    """corrected_memory at q = 2 in Stim's language."""
    names = {"H": "H", "CNOT": "CX", "CNOT_INV": "CX", "M": "M", "M_X": "MX"}
    lines, records = [], 0
    for op in c.operations:
        a, b, params = op.qudit_index, op.target_index, op.params or {}
        if op.name == "N1":
            kind, p = params["noise_channel"], params["prob"]
            # sdim's probability is that of a non-identity error.
            lines.append(f"{ {'d': 'DEPOLARIZE1', 'f': 'X_ERROR', 'p': 'Z_ERROR'}[kind]}({p}) {a}")
        elif op.name == "FEEDBACK":
            gate = "CX" if params["pauli"].startswith("X") else "CZ"
            lines.append(f"{gate} rec[{params['rec']}] {a}")
        elif op.name in ("DETECTOR", "LOGICAL_OBSERVABLE"):
            targets = " ".join(f"rec[-{k}]" for k in re.findall(r"rec\[-(\d+)\]", params["expr"]))
            lines.append(f"DETECTOR {targets}" if op.name == "DETECTOR" else f"OBSERVABLE_INCLUDE(0) {targets}")
        else:
            lines.append(f"{names[op.name]} {a}" + ("" if b is None else f" {b}"))
            records += op.name in ("M", "M_X")
    return "\n".join(lines)


@pytest.mark.parametrize("method", ("frame", "dem"))
def test_rates_against_stim(method):
    stim = pytest.importorskip("stim")
    c = corrected_memory(2)
    shots = 200000
    np.random.seed(5)
    detectors, observables = FeedbackProgram(c).sample_detectors(shots, method=method)
    theirs, their_observables = stim.Circuit(stim_text(c)).compile_detector_sampler(seed=5).sample(
        shots, separate_observables=True)
    for found, expected in ((detectors, theirs), (observables, their_observables)):
        p = expected.mean(axis=0)
        assert np.all(np.abs(found.mean(axis=0) - p) < 6 * np.sqrt(p * (1 - p) * 2 / shots) + 1e-4)


@pytest.mark.parametrize("q", (2, 3))
def test_noisy_samples_follow_the_law(q):
    rng = random.Random(100 + q)
    np.random.seed(q)
    random.seed(q)
    done, shots = 0, 40000
    while done < 8:
        c = random_circuit(rng, q, 2 if q > 2 else 3, noise=True)
        if not 1 <= sum(o.name == "N1" for o in c.operations) <= 2:
            continue
        done += 1
        law = _statevector.record_law(c)
        rows = FeedbackProgram(c).sample_measurements(shots)
        columns = [k for k, o in enumerate(o for o in c.operations if o.name in ("M", "M_X", "RESET"))
                   if o.name != "RESET"]
        found = collections.Counter(map(tuple, rows[:, columns].tolist()))
        assert set(found) <= set(law)
        for key, p in law.items():
            assert abs(found[key] / shots - p) < 6 * (max(p * (1 - p), 0) / shots) ** 0.5 + 2 / shots, (key, p)


@pytest.mark.parametrize("q", (2, 3, 5, 65537, 2147483629))
def test_one_reference_shot(q):
    """The frame rows follow the NumPy seed alone, and a changed circuit is rewritten."""
    c = corrected_memory(q)
    fed = FeedbackProgram(c)

    def rows(program, seed, shots=200):
        np.random.seed(seed)
        return (program.sample_measurements(shots),) + program.sample_detectors(shots)

    def same(first, second):
        return all(np.array_equal(a, b) for a, b in zip(first, second, strict=True))

    random.seed(1)
    state = random.getstate()
    first = rows(fed, 5)
    assert random.getstate() == state
    random.seed(2)
    assert same(rows(fed, 5), first) and same(rows(FeedbackProgram(c), 5), first)
    assert not same(rows(fed, 6), first)
    # NumPy's draws are those of a program that was built before the call.
    other = FeedbackProgram(c)
    np.random.seed(7)
    fed.sample_detectors(10)
    after = np.random.get_state()[1].tolist()
    np.random.seed(7)
    other.sample_detectors(10)
    assert np.random.get_state()[1].tolist() == after
    assert fed._program.kept
    # A gate appended, then a parameter of an instruction changed in place: rows and shot are those
    # of a new object, and a shot read after a change is that of its call.
    def shot(program):
        return [[r.measurement_value for rounds in qudit for r in rounds] for qudit in program.measurement_results]

    before = FeedbackProgram(c)
    before.sample_measurements(1)
    fed.sample_measurements(1)
    c.add_gate("M", 0)
    assert shot(fed) == shot(before)
    changed = rows(fed, 5)
    assert changed[0].shape[1] == first[0].shape[1] + 1 and same(changed, rows(FeedbackProgram(c), 5))
    noise = next(o for o in c.operations if o.name == "N1")
    noise.params["prob"] = 1.0
    noisy = rows(fed, 5)
    assert not same(noisy, changed) and same(noisy, rows(FeedbackProgram(c), 5))


def test_the_dimension_and_gates_checked_again():
    c = Circuit(2, 3)
    c.add_gate("M", 0)
    c.add_gate("CNOT", "rec[-1]", 1)
    c.add_gate("M", 1)
    fed = FeedbackProgram(c)
    c.dimension = 4
    for call in (lambda: rewrite(c), lambda: FeedbackProgram(c), lambda: fed.sample_measurements(1)):
        with pytest.raises(ValueError, match="FEEDBACK needs a prime dimension, not 4"):
            call()
    for q, name in ((2, "T"), (3, "TPP"), (3, "SPP")):
        c = Circuit(2, q)
        c.add_gate("M", 0)
        c.add_gate("CNOT", "rec[-1]", 1)
        if name == "T":
            c.add_gate(name, 0)
        else:
            c.add_gate(name, "Z0")
        with pytest.raises(ValueError) as expected:
            Program(rewrite_free(c))
        with pytest.raises(ValueError) as found:
            rewrite(c)
        assert str(found.value) == str(expected.value) and name in str(found.value)


def rewrite_free(c):
    """c with a TICK in the place of its FEEDBACK."""
    out = Circuit(c.num_qudits, c.dimension)
    for op in c.operations:
        out.add_gate("TICK") if op.name == "FEEDBACK" else out.operations.append(op)
    return out


def instructions(c):
    return [(op.name, op.gate_name, op.gate_id, op.qudit_index, op.target_index, op.params or {})
            for op in c.operations]


def as_a_list(c):
    """The same circuit with a list of operations, which the Python pass reads."""
    out = Circuit(c.num_qudits, c.dimension)
    out.gate_data = c.gate_data
    out.operations = list(c.operations)
    return out


def built(seed, q):
    """A circuit whose calls act on several qudits, some counted from the end, with what random_circuit has."""
    rng = random.Random(seed)
    n = rng.randrange(2, 7)
    c = Circuit(n, q)
    records = 0

    def qudits():
        return [rng.randrange(-n, n) for _ in range(rng.randrange(1, 4))]

    for _ in range(rng.randrange(0, 30)):
        kind = rng.randrange(10)
        if kind == 0:
            c.add_gate(rng.choice(("H", "P", "X", "Z_INV", "H_INV")), qudits())
        elif kind == 1:
            pairs = [rng.sample(range(n), 2) for _ in range(rng.randrange(1, 3))]
            c.add_gate(rng.choice(("CNOT", "CZ_INV", "SWAP")), [a for a, _ in pairs], [b - n for _, b in pairs])
        elif kind == 2:
            c.add_gate(rng.choice(("I", "RESET")), qudits())
        elif kind == 3:
            targets = qudits()
            c.add_gate(rng.choice(("M", "M_X")), targets)
            records += len(targets)
        elif kind == 4:
            c.add_gate("N1", qudits(), noise_channel="d", prob=0.1)
        elif kind == 5 and records:
            c.add_gate("DETECTOR", expr=f"rec[{-rng.randrange(1, records + 1)}]")
        elif kind >= 6 and records:
            name = rng.choice(("CNOT", "CNOT_INV", "CZ", "CZ_INV"))
            c.add_gate(name, f"rec[{-rng.randrange(1, min(records, 4) + 1)}]", rng.randrange(-n, n))
        elif records:
            a = rng.randrange(n)
            c.add_gate("M", a)
            c.add_gate("CNOT_INV", "rec[-1]", a)
            records += 1
    return c


@pytest.mark.parametrize("q", (2, 3, 5, 7, 65537, 2147483629))
def test_the_pass_over_the_arrays_gives_the_circuit_of_the_python_pass(q):
    if _backend._native() is None:
        pytest.skip("needs sdim._native")
    taken = 0
    for seed in range(300):
        c = built(seed, q)
        taken += _rewrite_store(c, c.__dict__["operations"]) is not None
        found = rewrite(c)
        # Neither circuit needed its list of operations for this.
        assert _backend.is_store(c.__dict__["operations"]) and _backend.is_store(found.circuit.__dict__["operations"])
        expected = rewrite(as_a_list(c))
        assert instructions(found.circuit) == instructions(expected.circuit), seed
        assert instructions(found.stripped) == instructions(expected.stripped), seed
        assert found.circuit.num_qudits == expected.circuit.num_qudits
        assert found.kept.tolist() == expected.kept.tolist()
        assert [int(row) for row in found.ir_rows] == expected.ir_rows
    assert taken == 300


@pytest.mark.parametrize("dimension", (2, 3))
def test_a_circuit_read_from_stim_text(dimension):
    text = "H 0\nCX 0 1\nREPEAT 3 {\n  M 1\n  CX rec[-1] 1\n  MX 0\n  CZ rec[-1] 2\n  MR 2\n  DETECTOR rec[-3]\n}\nM 0 1 2"
    c = from_stim(text, dimension)
    found, expected = rewrite(c), rewrite(as_a_list(from_stim(text, dimension)))
    assert instructions(found.circuit) == instructions(expected.circuit)
    assert instructions(found.stripped) == instructions(expected.stripped)
    assert found.kept.tolist() == expected.kept.tolist()


@pytest.mark.parametrize("make", (lambda c: c, as_a_list))
def test_the_sampler_of_a_circuit_in_either_form(make):
    c = corrected_memory(3)
    np.random.seed(5)
    detectors, observables = FeedbackProgram(corrected_memory(3)).sample_detectors(50)
    np.random.seed(5)
    again = FeedbackProgram(make(c)).sample_detectors(50)
    assert (again[0] == detectors).all() and (again[1] == observables).all()
    program = FeedbackProgram(make(c))
    rows = program.sample_measurements(2).shape[1]
    c.add_gate("M", 0)
    if make is not as_a_list:                   # the list is a copy
        assert program.sample_measurements(2).shape[1] == rows + 1


@pytest.mark.parametrize("q", (2, 3, 4, 5, 65537, 2147483629))
def test_the_replayed_shot_leaves_a_reset_qudit_in_zero(q):
    c = Circuit(2, q)
    c.add_gate("H", 0)
    c.add_gate("CNOT", 0, 1)
    c.add_gate("RESET", 0)
    c.add_gate("M", [0, 1])
    fed = FeedbackProgram(c)
    np.random.seed(3)
    for _ in range(20):
        fed.sample_measurements(1, method="tableau")
        results = fed.measurement_results
        first, last = (result[0].measurement_value for result in results[0])
        assert last == 0 and results[1][0][0].measurement_value == first


def test_an_edited_gate_id_on_a_qudit_counted_from_the_end():
    c = Circuit(2, 3)
    c.add_gate("M", 0)
    c.add_gate("CNOT", "rec[-1]", 0)
    c.add_gate("Z", -1)
    c.add_gate("M", 1)
    c.operations[2].gate_id = 1                 # X, whatever its names say
    assert FeedbackProgram(c).sample_measurements(20)[:, -1].tolist() == [1] * 20


def test_every_gate_id_on_a_qudit_counted_from_the_end():
    def made(gate_id, two, qudit, q):
        c = Circuit(3, q)
        c.add_gate("H", 0)
        c.add_gate("M", 0)
        c.add_gate("CNOT", "rec[-1]", 1)
        if two:
            c.add_gate("CZ", qudit, 0)
        else:
            c.add_gate("Z", qudit)
        c.operations[-1].gate_id = gate_id
        c.add_gate("M", [0, 1, 2])
        return c

    def outcome(c, run):
        try:
            return run(c)
        except (ValueError, IndexError, TypeError, KeyError) as error:
            return type(error), str(error)

    def samples(c):
        np.random.seed(7)
        return FeedbackProgram(c).sample_measurements(30).tolist()

    ran = 0
    for q in (2, 3):
        for gate_id in Circuit(1, q).gate_data.gateMap.values():
            gate_id = gate_id.gate_id
            two = gate_id in (9, 10, 11, 12, 13, 18)
            acts = 1 <= gate_id <= 18 or gate_id == 22      # the others keep their index, which nothing reads
            for run in (lambda c: instructions(rewrite(c).circuit), samples) if acts else (samples,):
                last = outcome(made(gate_id, two, -1, q), run)
                assert last == outcome(made(gate_id, two, 2, q), run), (q, gate_id)
                ran += isinstance(last, list)
    assert ran > 60


def test_every_gate_name_on_a_qudit_counted_from_the_end():
    # Aliases such as MR keep their names in both passes.
    taken = 0
    gates = Circuit(1, 2).gate_data
    for name in [*gates.gateMap, *gates.aliasMap]:
        c = Circuit(3, 2)
        c.add_gate("M", 0)
        c.add_gate("CNOT", "rec[-1]", 1)
        try:
            if Circuit(1, 2).gate_data.get_gate_id(name) in (9, 10, 11, 12, 13):
                c.add_gate(name, -1, 0)
            else:
                c.add_gate(name, -1)
            expected = instructions(rewrite(as_a_list(c)).circuit)
        except (ValueError, IndexError, TypeError, KeyError):
            continue                            # needs params, or is refused
        assert instructions(rewrite(c).circuit) == expected, name
        taken += 1
    assert taken > 20


@pytest.mark.parametrize("name", ("num_qudits", "dimension"))
def test_a_size_that_is_not_an_integer(name):
    c = corrected_memory(3)
    setattr(c, name, 3.0)
    with pytest.raises(TypeError, match=f"^{name} must be an integer, not 3.0$"):
        FeedbackProgram(c)


def test_the_error_model_leaves_the_reference_shot():
    def outcomes(results):
        return [[result[0].measurement_value for result in rounds] for rounds in results]

    c = corrected_memory(3)
    fresh = FeedbackProgram(c)
    fresh.sample_detectors(5, method="dem")
    assert not any(fresh.measurement_results)
    fed = FeedbackProgram(c)
    random.seed(1)
    fed.sample_measurements(1, method="tableau")
    expected = outcomes(fed.measurement_results)
    fed.sample_measurements(1, method="tableau")          # read below, after the call with the model
    random.seed(1)
    fed.sample_measurements(1, method="tableau")
    random.seed(2)
    fed.sample_detectors(5, method="dem")
    list(fed.iter_detectors(5, method="dem"))
    assert outcomes(fed.measurement_results) == expected
    c.add_gate("M", 0)                                  # the model of a changed circuit
    fed.sample_detectors(5, method="dem")
    assert outcomes(fed.measurement_results) == expected
    fed.sample_detectors(1)
    assert sum(map(len, fed.measurement_results)) == sum(map(len, expected)) + 1
