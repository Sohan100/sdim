"""Tags of Stim's text, off by default: both ways in text, in files, in every route, and in error models."""
import pickle
import random

import numpy as np
import pytest

from sdim import Circuit, Program, _backend, gatedata, magic, read_circuit, write_circuit
from sdim._tags import TaggedModel
from sdim.dem import DetectorErrorModel
from sdim.stim_io import from_stim, to_stim


@pytest.fixture(autouse=True)
def on(monkeypatch):
    monkeypatch.setattr(gatedata, "_TAGS", True)


TEXT = r"""R[start] 0 1 2
H[a#b] 0
CX[pair {] 0 1 1 2
X_ERROR[x](0.1) 0
DEPOLARIZE1[one](0.05) 0 1
DEPOLARIZE2[two](0.02) 0 1
PAULI_CHANNEL_1[c1](0.01, 0.02, 0.03) 2
TICK[t\Cu\Bv\nw]
MX[é] 1
M 0
DETECTOR[det](1, 2) rec[-1]
CZ[last] 0 2
M[m] 0 1 2
OBSERVABLE_INCLUDE[obs](1) rec[-1] rec[-2]
"""


def _lines_of(text):
    """(name, tag, targets of one instruction each) of a Stim circuit, with its instructions split."""
    stim = pytest.importorskip("stim")
    out = []
    for op in stim.Circuit(text).flattened():
        for group in op.target_groups() or [[]]:
            out.append((op.name, op.tag, [str(t) for t in group], op.gate_args_copy()))
    return out


def test_text_both_ways():
    c, info = from_stim(TEXT, return_info=True)
    assert [op.params.get("tag") for op in c.operations][:5] == ["start"] * 3 + ["a#b", "pair {"]
    text = to_stim(c, info)
    expected = [line for line in _lines_of(TEXT) if line[0] != "OBSERVABLE_INCLUDE"]
    assert [line for line in _lines_of(text) if line[0] != "OBSERVABLE_INCLUDE"] == expected
    assert text.endswith("OBSERVABLE_INCLUDE(0)\nOBSERVABLE_INCLUDE[obs](1) rec[-2] rec[-1]\n")
    assert to_stim(from_stim(text)) == to_stim(c)


def test_a_text_without_tags_takes_the_same_way_as_ever(monkeypatch):
    from sdim import stim_io
    calls = []
    monkeypatch.setattr(stim_io, "_from_stim_native", lambda *args: calls.append(args[0]))
    for text in ("M 0\nDETECTOR rec[-1]\n", "M[a] 0\nDETECTOR rec[-1]\n"):
        from_stim(text)
    assert calls == ["M 0\nDETECTOR rec[-1]\n"]


def test_heralds_and_lowered_instructions():
    for line in ("HERALDED_ERASE[h](0.1) 0", "HERALDED_PAULI_CHANNEL_1[h](0.1, 0.0, 0.2, 0.0) 0"):
        text = f"{line}\nM 0\n"
        assert to_stim(from_stim(text)) == text
    for line in ("MPP[p](0.1) X0*Z1", "E[p](0.1) X0 Z1 Y2", "SQRT_XX[p] 0 1", "MRX[p](0.1) 0"):
        c = from_stim(line + "\nTICK\n")
        assert {op.params.get("tag") for op in c.operations[:-1]} == {"p"} and "tag" not in c.operations[-1].params
    c = from_stim("E[p](0.1) X0\nELSE_CORRELATED_ERROR[p](0.1) Z0\nX 0\n")
    assert [op.params.get("tag") for op in c.operations] == ["p", None]


def test_magic_instructions():
    text = "M 0\nCX[f] rec[-1] 1\nCCZ[z] 0 1 2\nTPP[r] X0*Y1\nT[t] 0\nOUTPUT_QUBITS[o] out 0 1\nDECISION[d](0) rec[-1]\n"
    assert to_stim(from_stim(text)) == text
    c = Circuit(3, 2)
    c.add_gate("M", 0)
    c.add_gate("CNOT", "rec[-1]", 1, tag="a")
    c.add_gate("CCZ", [0, 1, 2], tag="b")
    c.add_gate("TPP", "X0*Z1", tag="c")
    assert [op.params.get("tag") for op in c.operations] == [None, "a", "b", "c"]


@pytest.mark.parametrize("text, words", [
    ("REPEAT[a] 2 {\nX 0\n}", "line 1: a tag on REPEAT"), ("X 0\nX[a\\q] 0", "line 2: a tag has the unknown escape"),
    ("OBSERVABLE_INCLUDE[a](0) rec[-1]\nOBSERVABLE_INCLUDE[b](0) rec[-1]", "line 3: the lines of observable 0"),
    ("E[a](0.1) X0\nELSE_CORRELATED_ERROR(0.1) Z0", "line 3: the lines of an ELSE_CORRELATED_ERROR"),
    ("X[a]b] 0", "line 2: "), ("X [a] 0", "line 2: "),
])
def test_refused_text(text, words):
    if words.startswith("line 3") or words == "line 2: ":
        text = "M 0\n" + text
    with pytest.raises(ValueError, match=words):
        from_stim(text)


@pytest.mark.parametrize("name", ["S", "S_DAG", "SQRT_Z", "sqrt_z_dag", "SPP", "SPP_DAG", "I"])
def test_tags_that_stand_for_another_gate(name):
    target = "X0" if "PP" in name else "0"
    for tag in ("T", "R_X(theta=0.1*pi)", "R_Y(1)", "R_Z(1)", "R_PAULI(1)", "U3(1,2,3)"):
        if (name, tag) != ("I", "T"):
            with pytest.raises(ValueError, match="line 2: .* stands for a gate that isn't Clifford"):
                from_stim(f"H 0\n {name}[{tag}] {target}\n")
    for text in (f"{name}[t] {target}", f"{name}[a T] {target}", "H[T] 0", "Z[R_Z(1)] 0", "I[T] 0"):
        from_stim(text)


def test_in_loops_and_empty():
    c = from_stim("REPEAT 2 {\n X[a] 0\n Z[] 0\n}\n")
    assert [op.params for op in c.operations] == [{"tag": "a"}, {}] * 2


def test_off_nothing_changes(monkeypatch):
    monkeypatch.setattr(gatedata, "_TAGS", False)
    with pytest.raises(ValueError, match="line 1"):
        from_stim("X[a] 0\n")
    with pytest.raises(ValueError, match="N1 does not take"):
        Circuit(1, 3).add_gate("N1", 0, tag="a")
    c = Circuit(1, 2)
    c.add_gate("H", 0, tag="a")
    assert to_stim(c) == "H 0\n"


def _tagged(q, tags):
    c = Circuit(3, q)

    def add(name, *args, **params):
        c.add_gate(name, *args, **params, **({"tag": f"{name} {len(c.operations) % 3}"} if tags else {}))
    add("RESET", [0, 1, 2])
    add("H", 0)
    add("N1", [0, 1], prob=0.1)
    add("N1", 1, noise_channel="f", prob=0.2)
    add("N1", 1, pauli_probs={"X": 0.1, "Z": 0.05})
    add("N1", 2, pauli_probs={"X*": 0.1} if q > 2 else {"X": 0.1})
    add("CNOT", 0, 1)
    add("MUL", 2, a=1)
    add("N2", 0, 1, prob=0.1)
    add("N2", 0, 1, pauli_probs={"X,Z": 0.1})
    add("N2", 0, 1, pauli_probs={"X*,I": 0.1} if q > 2 else {"X,I": 0.1})
    add("CNOT_INV", 0, 1)
    add("H_INV", 0)
    add("M", [0, 1, 2])
    add("TICK")
    add("DETECTOR", expr="rec[-1]")
    add("DETECTOR", expr="rec[-2] + rec[-3]")
    add("LOGICAL_OBSERVABLE", expr="rec[-2]")
    return c


ROUTES = {
    "frame": lambda c: np.hstack(Program(c).sample_detectors(400)),
    "dem": lambda c: np.hstack(Program(c).sample_detectors(400, method="dem")),
    "records": lambda c: Program(c).sample_measurements(400),
    "tableau": lambda c: Program(c).sample_measurements(20, method="tableau"),
    "simulate": lambda c: [str(m) for m in Program(c).simulate()],
    "magic": lambda c: np.hstack(magic.compile_sampler(c, seed=1).sample(400)[:2]),
    "model": lambda c: str(DetectorErrorModel.from_circuit(c)),
    "unmerged": lambda c: str(DetectorErrorModel.from_circuit(c, merge=False)),
}


@pytest.mark.parametrize("native", [True, False])
@pytest.mark.parametrize("q", [2, 3, 65537])
@pytest.mark.parametrize("route", ROUTES)
def test_no_route_notices_a_tag(route, q, native):
    results = []
    for tags in (False, True):
        np.random.seed(1)
        random.seed(1)
        c = _tagged(q, tags)
        assert not tags or all(op.params["tag"].startswith(op.name) for op in c.operations)
        if native:
            results.append(ROUTES[route](c))
        else:
            with _backend._without_native():
                results.append(ROUTES[route](c))
    assert np.array_equal(*results)


def test_files_and_pickles(tmp_path):
    c = _tagged(3, True)
    c.add_gate("TICK", tag='a "b" \\ é ] #')
    write_circuit(c, "c.chp", directory=str(tmp_path))
    for again in (read_circuit(str(tmp_path / "c.chp")), pickle.loads(pickle.dumps(c))):
        assert [(op.name, op.params) for op in again.operations] == [(op.name, op.params) for op in c.operations]


def test_calls_with_many_tags():
    c = Circuit(1, 3)
    for k in range(3000):
        c.add_gate("N1", 0, prob=0.1, tag=str(k))
    assert [op.params["tag"] for op in c.operations] == [str(k) for k in range(3000)]
    with pytest.raises(ValueError, match="N1 does not take"):
        c.add_gate("N1", 0, porb=0.1, tag="a")
    with pytest.raises(ValueError, match="tag must be text"):
        c.add_gate("H", 0, tag=3)


# --------------------------------------------------------------------------
# Error models


def _probabilities(parts):
    return {(tag, frozenset(m.generators[0])): m.probability / 2 for tag, part in parts.items()
            for m in part.to_lines().mechanisms}


def test_models_equal_stims():
    stim = pytest.importorskip("stim")
    for seed in range(60):
        rng = random.Random(seed)
        lines = ["R 0 1 2"]
        for _ in range(14):
            a, b = rng.sample(range(3), 2)
            tag = rng.choice(["", "[a]", "[b c]", "[a]"])
            lines.append(rng.choice([f"X_ERROR{tag}(0.1) {a}", f"DEPOLARIZE1{tag}(0.05) {a}", f"CX {a} {b}", f"H {a}\nH {a}",
                                     f"DEPOLARIZE2{tag}(0.02) {a} {b}", f"X_ERROR{tag}(0.2) {a} {b}"]))
        lines += ["M 0 1 2", "DETECTOR rec[-1]", "DETECTOR rec[-2]", "OBSERVABLE_INCLUDE(0) rec[-3]"]
        text = "\n".join(lines) + "\n"
        theirs = {}
        for e in stim.Circuit(text).detector_error_model():
            if e.type == "error":
                key = frozenset(t.val if t.is_relative_detector_id() else 2 + t.val for t in e.targets_copy())
                theirs[e.tag or None, key] = e.args_copy()[0]
        assert _probabilities(TaggedModel.from_circuit(from_stim(text)).parts) == pytest.approx(theirs, rel=1e-9)


@pytest.mark.parametrize("q", [2, 3, 5])
def test_model_text(q, tmp_path):
    c = _tagged(q, True)
    c.add_gate("N1", 0, prob=0.1)
    model = TaggedModel.from_circuit(c)
    assert len(model.parts) > 3
    path = tmp_path / "model.txt"
    path.write_text(str(model), encoding="utf-8")
    again = TaggedModel.read_from_file(path)
    assert str(again) == str(model) and list(again.parts) == list(model.parts)
    assert 'TAG "N1 2" ERROR' in str(model) or "TAG" in str(model)
    from tests._law import dem_law
    law = dem_law(DetectorErrorModel.from_circuit(c))
    np.testing.assert_allclose(dem_law(model.without_tags()), law, atol=1e-12)
    plain = tmp_path / "plain.txt"
    DetectorErrorModel.from_circuit(c).write_to_file(str(plain))
    assert list(TaggedModel.read_from_file(plain).parts) == [None]
    with pytest.raises(ValueError):
        DetectorErrorModel.read_from_file(str(path))


def test_a_noise_model_keeps_tags():
    NoiseModel = pytest.importorskip("shepherd.noise_model").NoiseModel
    c = from_stim("R[r] 0 1\nCX[c] 0 1\nX 0\nM[m] 0 1\nDETECTOR[d] rec[-1]\n" * 100)
    noisy = NoiseModel.circuit_level(2, 0.01).apply(c)
    kept = [(op.name, op.params) for op in noisy.operations if op.name not in ("N1", "N2")]
    assert kept == [(op.name, op.params) for op in c.operations] and len(kept) < len(noisy.operations)


@pytest.mark.parametrize("name, qudits, params", [
    ("H", (0,), {}), ("CNOT", (0, 1), {}), ("M", (0,), {}), ("N1", (0,), {"prob": 0.1}),
    ("N1", (0,), {"pauli_probs": {"X": 0.1}}), ("N2", (0, 1), {"prob": 0.1}), ("CNOT", ("rec[-1]", 1), {}),
    ("DETECTOR", (), {"expr": "rec[-1]"}), ("LOGICAL_OBSERVABLE", (), {"expr": "rec[-1]"}),
])
@pytest.mark.parametrize("add", ["add_gate", "add_gates"])
def test_a_call_is_checked_each_time(name, qudits, params, add):
    """A call like one before with another tag: only text goes in, and an empty tag is no tag, as in Stim."""
    c = Circuit(2, 2)
    c.add_gate("M", 0)
    call = getattr(c, add)
    for _ in range(3):
        call(name, *qudits, tag="a", **params)
        with pytest.raises(ValueError, match="tag must be text"):
            call(name, *qudits, tag=3, **params)
        call(name, *qudits, tag="", **params)
    assert ["tag" in (op.params or {}) for op in c.operations[1:]] == [True, False] * 3
