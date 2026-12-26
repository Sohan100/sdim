"""Texts with MPP, M(p) and MX(p) are read into the object, with the ancilla that they are measured through."""
import copy
import pathlib
import pickle
import random
import sys

from types import SimpleNamespace

import numpy as np
import pytest

from sdim import Circuit, Program, _ancilla, _backend, _circuit_core, _streams, circuit_io, stim_io, write_circuit
from sdim.circuit import _ROW_TYPE
from sdim.dem import DetectorErrorModel
from sdim.magic import compile_sampler
from sdim.stim_io import from_stim, to_stim

sys.path.insert(0, str(pathlib.Path(__file__).parent))

pytestmark = pytest.mark.skipif(not _backend.native_available(), reason="needs the extension")


def unread(circuit):
    return getattr(circuit.__dict__["operations"], "unread", None) is not None


def through_arrays(text, q=2):
    """from_stim without the object."""
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(_backend._native(), "_CircuitCore", SimpleNamespace(from_text=lambda *args: None))
        circuit = from_stim(text, q)
    assert not unread(circuit)
    return circuit


def product(rng, n):
    qubits = rng.sample(range(n), rng.randrange(1, min(n, 9) + 1))
    letters = rng.choice(("Z", "X", "XYZ"))
    star = rng.choice(("*", "*", "*", " * "))
    return star.join(rng.choice(("", "", "!")) + rng.choice(letters) + str(a) for a in qubits)


def random_text(rng, q, lines=25, magic=False):
    n = rng.choice((2, 5, 20))
    out, measured, depth = [], 0, 0
    for _ in range(lines):
        kind = rng.randrange(12)
        some = " ".join(map(str, rng.sample(range(n), rng.randrange(1, n + 1))))
        p = rng.choice(("0", "0.125", "0.01", "1e-3", "0.5" if q == 2 else "0.25"))
        if kind < 3 and q == 2:
            count = rng.randrange(1, 4)
            out.append(f"MPP{rng.choice(('', f'({p})'))} " + " ".join(product(rng, n) for _ in range(count)))
            measured += count
        elif kind < 5:
            out.append(f"{rng.choice(('M', 'MZ', 'MX'))}({p}) {some}")
            measured += len(some.split())
        elif kind == 5 and depth < 2:
            out.append(f"REPEAT {rng.randrange(1, 5)} {{")
            depth += 1
        elif kind == 6 and depth and out[-1][0] != "R":
            out.append("}")
            depth -= 1
        elif kind == 7 and measured:
            out.append("DETECTOR(1, 2) " + " ".join(f"rec[-{rng.randrange(1, min(measured, 30) + 1)}]" for _ in range(3)))
        elif kind == 8 and measured and magic:
            out.append(f"CX rec[-{rng.randrange(1, min(measured, 9) + 1)}] {rng.randrange(n)}")
        elif kind == 9:
            out.append(f"DEPOLARIZE1(0.1) {some}" if q > 2 or rng.random() < 0.4 else f"Y_ERROR({p}) {some}")
        elif kind == 10 and magic:
            out.append(f"T {rng.randrange(n)}")
        else:
            out.append(f"{rng.choice(('H', 'S', 'R', 'M', 'RX'))} {some}")
            measured += len(some.split()) * (out[-1][:2] == "M ")
    out += ["H 0"] * (out[-1].startswith("REPEAT")) + ["}"] * depth
    if measured:
        out.append("OBSERVABLE_INCLUDE(1) rec[-1]")
    return "\n".join(out) + "\n"


def rows_of(circuit):
    """The arrays of the circuit, without its gate tables."""
    store = circuit.__dict__["operations"]
    if store.unread is not None:
        store._read_in()
    if store.pending:
        store._pack()
    rows = np.frombuffer(bytes(store.rows), _ROW_TYPE)
    # Two equal noise values can have one or two entries in the table, which nothing outside of the store sees.
    names = [name for name in rows.dtype.names if name != "param"]
    noisy = np.isin(rows["gate"], (17, 18))
    values = [store.params[k] if there else k for k, there in zip(rows["param"].tolist(), noisy.tolist())]
    return rows[names].tolist(), values, bytes(store.qudits), bytes(store.targets), bytes(store.terms), [head[1:] for head in store.heads]


def sharing(circuit):
    """Which instructions share their params dict, and which are one object."""
    first = {}
    return [(first.setdefault(id(op), i), first.setdefault(id(op.params), i)) for i, op in enumerate(circuit.operations)]


def same(circuit, want):
    assert (circuit.num_qudits, circuit.dimension) == (want.num_qudits, want.dimension)
    assert (circuit._ancilla, circuit._ancilla_uses) == (want._ancilla, want._ancilla_uses) if hasattr(want, "_ancilla") else (
        not hasattr(circuit, "_ancilla"))
    assert _ancilla.ancilla_of(circuit) == _ancilla.ancilla_of(want)
    assert circuit == want and (want.dimension > 2 or to_stim(circuit) == to_stim(want))


def texts(q, count, lines=25):
    for seed in range(count):
        yield random_text(random.Random(1000 * q + seed), q, lines)


@pytest.mark.parametrize("q", [2, 3, 5, 2147483629])
def test_the_object_is_that_of_the_arrays(q):
    read = 0
    for text in [*texts(q, 150), *(random_text(random.Random(seed), 2, magic=True) for seed in range(100 * (q == 2)))]:
        circuit, want = from_stim(text, q), through_arrays(text, q)
        read += unread(circuit)
        core, other = _circuit_core.held_core(circuit)[0], _circuit_core.held_core(want)[0]
        assert (core.num_qudits, core.totals()) == (other.num_qudits, other.totals()), text
        assert core.operations() == other.operations(), text
        if q == 2 and " * " not in text:        # else the other way is the reader in Python, which writes loops out
            assert rows_of(circuit) == rows_of(want), text
        same(circuit, want)
        if q == 2 and " * " not in text:
            assert sharing(circuit) == sharing(want), text
    assert read == 150 + 100 * (q == 2)


@pytest.mark.parametrize("events", [False, True])
@pytest.mark.parametrize("q", [2, 3, 65537])
def test_the_calls_give_the_same_rows(q, events, monkeypatch):
    monkeypatch.setattr(_streams, "EVENTS", events)
    calls = [lambda c: Program(c).sample_detectors(1), lambda c: Program(c).sample_detectors(300), lambda c: Program(c).sample_measurements(5),
             lambda c: Program(c).sample_measurements(1, method="tableau"),
             lambda c: [str(m) for m in np.ravel(np.array(Program(c).simulate(1), dtype=object))]]

    def seeded(call, circuit):
        random.seed(5)
        np.random.seed(5)
        made = call(circuit)
        return [np.asarray(x).tolist() for x in (made if isinstance(made, tuple) else (made,))], random.random(), np.random.random()
    for text in texts(q, 12):
        for call in calls:
            assert seeded(call, from_stim(text, q)) == seeded(call, through_arrays(text, q)), text


@pytest.mark.parametrize("q", [2, 3])
def test_the_error_model_is_the_same(q):
    for text in texts(q, 30, 12):
        made = []
        for circuit in (from_stim(text, q), through_arrays(text, q)):
            try:
                made.append(str(DetectorErrorModel.from_circuit(circuit)))
            except ValueError as error:
                made.append(str(error))
        assert made[0] == made[1], text


def test_the_magic_sampler_gives_the_same_rows():
    for seed in range(20):
        text = random_text(random.Random(seed), 2, 14, magic=True)
        made = []
        for circuit in (from_stim(text), through_arrays(text)):
            try:
                made.append([np.asarray(x).tolist() for x in compile_sampler(circuit, seed=3).sample(50)])
            except ValueError as error:
                made.append(str(error))
        assert made[0] == made[1], text


CHANGES = {
    "+": lambda c, o: c + o, "o+c": lambda c, o: o + c, "*": lambda c, o: c * 3, "copy": lambda c, o: copy.copy(c),
    "deepcopy": lambda c, o: copy.deepcopy(c), "pickle": lambda c, o: pickle.loads(pickle.dumps(c)),
    "+=": lambda c, o: c.__iadd__(o), "*=": lambda c, o: c.__imul__(2), "c+c": lambda c, o: c + c,
    "gate on the ancilla": lambda c, o: (c.add_gate("H", c.num_qudits - 1), c + o)[1],
    "negative qudit": lambda c, o: (c.add_gate("H", -1), c + o)[1], "listed": lambda c, o: (c.operations, c + o)[1],
}


@pytest.mark.parametrize("q", [2, 3])
@pytest.mark.parametrize("change", CHANGES)
def test_joins_move_the_ancilla(change, q):
    others = ["H 30\nM 30", "M(0.1) 0", "M(0.25) 25\nDETECTOR rec[-1]"]
    for i, text in enumerate(texts(q, 24)):
        made = [CHANGES[change](read(text, q), read(others[i % 3], q)) for read in (from_stim, through_arrays)]
        same(*made)


def test_a_file_is_the_same(tmp_path):
    for i, text in enumerate(texts(2, 10)):
        paths = [write_circuit(c, f"{i}{k}.chp", directory=str(tmp_path)) for k, c in enumerate((from_stim(text), through_arrays(text)))]
        assert len({pathlib.Path(p).read_text(encoding="utf-8") for p in paths}) == 1
        assert circuit_io.read_circuit(paths[0]) == circuit_io.read_circuit(paths[1])


@pytest.mark.parametrize("text", ["MPP X0*X0", "MPP X0*Z0*X1*Z1", "MPP !X0*X0", "MPP(0.7) X0*X1", "M(0.9) 0", "M(0.1) !0", "MPP[a] X0",
                                  "MPP X16777215", "MPP X0 * X1", "mpp X0", "MR(0.1) 0", "MPP(0) X0", "MPP", "M(0.1)", "MPP(-0) Z0",
                                  "MXX 0 1", "REPEAT 3 {\nREPEAT 5 {\nMPP X0\n}\nM(0.1) 1\n}", "M(0.1) 0\nM 0\nMX(0.1) 0", "MPAD 0", "Y_ERROR(0.1) 0 1 0", "Y_ERROR(0) 0 5", "Y_ERROR(0.7) 0", "Y_ERROR[a](0.1) 1", "Y_ERROR(0.1)", "MX(0.1) 0\nY_ERROR(0.1) 3"])
def test_what_the_object_takes_and_what_it_leaves(text):
    same(from_stim(text), through_arrays(text))


@pytest.mark.parametrize("q", [2, 3])
@pytest.mark.parametrize("text", [
    "MPP X0*", "MPP *X0", "MPP X", "MPP W0", "MPP 0", "MPP x0", "MPP !!X0", "MPP X0**X1", "MPP X0*Y0", "MPP X0*Z0*Y1", "MPP X0,X1", "MPP X-1", "MPP X0 rec[-1]",
    "MPP(2) X0", "MPP(-0.1) X0", "MPP(0.1, 0.2) X0", "MPP() X0", "MPP(x) X0", "MPP(nan) X0", "MPP(0.1 X0", "MPP X16777216", "MPP X0*X1 {",
    "M(2) 0", "M(-1) 0", "MX(0.1, 0.1) 0", "M(0.1) x", "M(0.1) -1", "M(0.8) 0\nNOPE", "MPP X0\nDETECTOR rec[-2]", "REPEAT 2 {\nMPP X0",
    "MPP X0\n}", "M(0.1) 0 rec[-1]", "M(0.1) !0", "MPP X0", "Y_ERROR 0", "Y_ERROR(2) 0", "Y_ERROR(0.8) 0", "Y_ERROR(0.1, 0.1) 0", "Y_ERROR(0) x",
    "Y_ERROR(0.1) !0", "Y_ERROR(0.1) rec[-1]"])
def test_wrong_text_gives_the_same_error(text, q):
    found = []
    for read in (from_stim, lambda text, q: stim_io._from_stim_python(text, q)):
        try:
            found.append(read("H 0\n" + text, q))
        except ValueError as error:
            found.append((type(error), str(error)))
    assert found[0] == found[1]


@pytest.mark.parametrize("letter, taken", [("\u2014", True), ("\u00e9", True), ("\U0001f600", True), ("\u2027", True), ("\u202a", True), ("\u0084", True),
                                           ("\u0085", False), ("\u2028", False), ("\u2029", False), ("\x1c", False), ("\x0b", False)])
def test_comments_can_have_any_letter(letter, taken):
    for text in (f"H 0 # a {letter}\nM 0", f"# {letter}", f"# {letter}\nM 0", f"M 0 #{letter}H 0\n", f"M 0 # {letter}\n}}"):
        made = []
        for read in (from_stim, lambda text: stim_io._from_stim_python(text, 2)):
            try:
                made.append(read(text))
            except ValueError as error:
                made.append(str(error))
        assert made[0] == made[1]
        if "}" not in text:
            assert (_circuit_core.core_of_text(text) is not None) == taken
    assert _circuit_core.core_of_text(f"H {letter}0") is None


def test_loops_count_the_uses_without_running():
    circuit = from_stim("REPEAT 1000000 {\nREPEAT 1000 {\nMPP Z0*Z1\n}\n}\nM 0") if stim_io.MAX_INSTRUCTIONS >= 10 ** 9 else (
        from_stim("REPEAT 10000 {\nREPEAT 1000 {\nMPP Z0*Z1\n}\n}\nM 0"))
    assert unread(circuit) and circuit._ancilla == 2 and circuit._ancilla_uses[0] == 4 * 10 ** 7


def test_a_circuit_without_these_lines_has_no_ancilla():
    circuit = from_stim("H 0\nM(0) 0\nMX 1")
    assert unread(circuit) and circuit.num_qudits == 2 and not hasattr(circuit, "_ancilla")
    assert Circuit(2).num_qudits == 2 and _circuit_core.core_of_text("H 0").ancilla_uses == 0
