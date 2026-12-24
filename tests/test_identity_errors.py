"""Stim's I_ERROR and II_ERROR: read over by default, and kept, counted and checked with the switch on."""
import pickle
import random

import numpy as np
import pytest

from sdim import Circuit, Program, _backend, gatedata, magic, read_circuit, stim_io, write_circuit
from sdim.dem import DetectorErrorModel
from sdim.stim_io import from_stim, to_stim

LINES = ["I_ERROR 5", "I_ERROR(0.1) 5", "I_ERROR(0.1, 0.2) 5 5 0", "I_ERROR", "II_ERROR(0.1) 5 6", "II_ERROR 0 1 1 0",
         "II_ERROR(0.25, 0.5, 0.25) 2 3", "I_ERROR(0) 1", "I_ERROR(1) 1"]
REFUSED = ["I_ERROR(2) 5", "I_ERROR(0.6, 0.7) 5", "I_ERROR(-0.1) 5", "II_ERROR 5", "II_ERROR 5 5", "I_ERROR !3",
           "I_ERROR rec[-1]", "II_ERROR 1 2 3", "I_ERROR X1"]


@pytest.fixture
def kept(monkeypatch):
    monkeypatch.setattr(gatedata, "_IDENTITY_ERRORS", True)


def test_off_both_lines_are_read_over():
    for line in LINES:
        c = from_stim("M 0\n" + line + "\n")
        assert [op.name for op in c.operations] == ["M"]
    for line in REFUSED:
        with pytest.raises(ValueError, match="line 2"):
            from_stim("M 0\n" + line + "\n")
    with pytest.raises(ValueError, match="Gate I_ERROR not found"):
        Circuit(1, 2).add_gate("I_ERROR", qudits=[0])


@pytest.mark.parametrize("native", [True, False])
@pytest.mark.parametrize("line", ["I_ERROR 0", 'I_ERROR 0 args="0.1"', "II_ERROR 0 1", 'ii_error 0 1 args="0.1 0.2"', "I_ERROR"])
def test_off_a_file_with_these_lines_is_refused_by_name(line, native, tmp_path, monkeypatch):
    if not native:
        monkeypatch.setattr(_backend, "_native", lambda *args: None)
    path = tmp_path / "c.chp"
    path.write_text(f"a file\n#\nd 2\nH 0\n{line}\nM 0\n", encoding="utf-8")
    with pytest.raises(ValueError) as error:
        read_circuit(str(path))
    assert str(error.value) == f"{path}: gate line {line!r}: Gate {line.split()[0].upper()} not found"


def test_the_same_lines_as_stim_are_read_and_written_back(kept):
    stim = pytest.importorskip("stim")
    for line in LINES:
        text = f"M 0\n{line}\n"
        c = from_stim(text)
        assert c.num_qudits == stim.Circuit(text).num_qubits
        assert to_stim(c) == str(stim.Circuit(text)) + "\n"
    for line in REFUSED:
        with pytest.raises(ValueError):
            stim.Circuit("M 0\n" + line)
        with pytest.raises(ValueError, match="^line 2: "):
            from_stim("M 0\n" + line)


def test_in_any_case_and_in_loops(kept):
    c = from_stim("REPEAT 3 {\n i_error(0.5) 1\n}\n")
    assert [op.params for op in c.operations] == [{"qudits": (1,), "args": (0.5,)}] * 3


def _pair(q):
    """A circuit with and without the two instructions."""
    out = []
    for keep in (False, True):
        c = Circuit(3, q)
        c.add_gate("RESET", [0, 1, 2])
        c.add_gate("N1", 0, prob=0.3)
        if keep:
            c.add_gate("I_ERROR", qudits=[0, -1], args=[0.1, 0.2])
        c.add_gate("CNOT", 0, 1)
        if keep:
            c.add_gate("II_ERROR", qudits=[0, 1, 1, 2])
        c.add_gate("M", [0, 1])
        c.add_gate("DETECTOR", expr="rec[-1] - rec[-2]")
        c.add_gate("LOGICAL_OBSERVABLE", expr="rec[-1]")
        out.append(c)
    return out


ROUTES = {
    "frame": lambda c: Program(c).sample_detectors(400),
    "dem": lambda c: Program(c).sample_detectors(400, method="dem"),
    "records": lambda c: Program(c).sample_measurements(400),
    "phase space": lambda c: Program(c).sample_measurements(400, method="phase_space"),
    "tableau": lambda c: Program(c).sample_measurements(20, method="tableau"),
    "one shot": lambda c: [str(m) for m in Program(c).simulate()],
    "model": lambda c: [(m.probability, m.generators) for m in DetectorErrorModel.from_circuit(c).mechanisms],
    "magic": lambda c: magic.compile_sampler(c, seed=1).sample(400),
}


@pytest.mark.parametrize("native", [True, False])
@pytest.mark.parametrize("q", [2, 3, 65537])
@pytest.mark.parametrize("route", ROUTES)
def test_every_route_skips_them(route, q, native, kept):
    if route == "phase space" and q == 2:
        return          # this method is for odd q
    results = []
    for c in _pair(q):
        np.random.seed(1)
        random.seed(1)
        if native:
            results.append(ROUTES[route](c))
        else:
            with _backend._without_native():
                results.append(ROUTES[route](c))
    plain, noted = results
    if isinstance(plain, tuple):
        plain, noted = map(np.concatenate, ([a.T for a in plain], [a.T for a in noted]))
    assert np.array_equal(plain, noted) if isinstance(plain, np.ndarray) else plain == noted


def test_files_and_pickles(kept, tmp_path):
    c = _pair(3)[1]
    write_circuit(c, "c.chp", directory=str(tmp_path))
    for again in (read_circuit(str(tmp_path / "c.chp")), pickle.loads(pickle.dumps(c))):
        assert [(op.name, op.params) for op in again.operations] == [(op.name, op.params) for op in c.operations]
    assert "38 0 1 1 2" in str(c)


@pytest.mark.parametrize("params", [{}, {"qudits": [3]}, {"qudits": [0.5]}, {"qudits": [0], "args": [2]},
                                    {"qudits": [0], "args": [float("nan")]}, {"qudits": [0], "prob": 0.1}])
def test_bad_calls(params, kept):
    with pytest.raises(ValueError, match="I_ERROR"):
        Circuit(3, 3).add_gate("I_ERROR", **params)


def test_the_native_reader_leaves_them_to_python(kept, monkeypatch):
    calls = []
    real = stim_io._from_stim_native
    monkeypatch.setattr(stim_io, "_from_stim_native", lambda *a: calls.append(1) or real(*a))
    from_stim("I_ERROR 0\n")
    assert not calls
    from_stim("H 0\n")
    assert calls
