"""SWEEP gates, off by default: the exact law of the records, Stim's converter, the text and the routes."""
import pickle
import random

import numpy as np
import pytest

from sdim import Circuit, Program, gatedata, read_circuit, write_circuit
from sdim._sweep import apply_map, num_sweep_values, record_map, sample_measurements, without_sweep
from sdim.dem import DetectorErrorModel
from sdim.gatedata import SweepError
from sdim.stim_io import from_stim, to_stim
from tests import _statevector

PAULIS = {"X": (1, 0), "X_INV": (-1, 0), "Z": (0, 1), "Z_INV": (0, -1), "Y": (1, 1)}


@pytest.fixture(autouse=True)
def on(monkeypatch):
    monkeypatch.setattr(gatedata, "_SWEEP_VALUES", True)


def _dense(entries):
    sweep, record, value, shape = entries
    out = np.zeros(shape, dtype=object)
    out[sweep, record] = value
    return out


def _random(rng, q, n, layers, measurements, feedback=False):
    c = Circuit(n, q)
    records = 0
    for _ in range(layers):
        a, b = rng.sample(range(n), 2)
        kind = rng.randrange(8)
        if kind < 2:
            c.add_gate(rng.choice(["H", "H_INV", "P", "P_INV"]), a)
        elif kind < 4:
            c.add_gate(rng.choice(["CNOT", "CNOT_INV", "CZ", "CZ_INV", "SWAP"]), a, b)
        elif kind == 4:
            c.add_gate("SWEEP", a, index=rng.randrange(3), pauli=rng.choice(list(PAULIS)))
        elif kind == 5 and records < measurements:
            c.add_gate(rng.choice(["M", "M_X"]), a)
            records += 1
        elif kind == 6:
            c.add_gate("MUL", a, a=rng.randrange(1, q)) if rng.random() < .5 else c.add_gate("RESET", a)
        elif feedback and records:
            c.add_gate(rng.choice(["CNOT", "CZ", "CNOT_INV"]), f"rec[-{rng.randrange(1, records + 1)}]", a)
    c.add_gate("SWEEP", 0, index=2, pauli="Y")
    c.add_gate("M", list(range(n)))
    return c


def _with_real_gates(c, values):
    out = Circuit(c.num_qudits, c.dimension)
    for op in c.operations:
        if op.name != "SWEEP":
            out.operations.append(op)
            continue
        x, z = PAULIS[op.params["pauli"]]
        for gate, power in (("Z", z), ("X", x)):
            for _ in range(values[op.params["index"]] * power % c.dimension):
                out.add_gate(gate, op.qudit_index)
    return out


@pytest.mark.parametrize("feedback", [False, True])
@pytest.mark.parametrize("q", [2, 3, 5])
def test_exact_law_of_the_records(q, feedback):
    """The state vector's law with the values written as gates is its law without them, moved by the map."""
    for seed in range(25 if q < 5 else 8):
        rng = random.Random(seed)
        c = _random(rng, q, 2, 14, 2, feedback)
        moved = _dense(record_map(c))
        plain = _law(without_sweep(c))
        for _ in range(3):
            values = [rng.randrange(q) for _ in range(3)]
            law = _law(_with_real_gates(c, values))
            shift = np.array(values, dtype=object) @ moved % q
            expected = {tuple(int(v) for v in (np.array(key) + shift) % q): p for key, p in plain.items()}
            assert law.keys() == expected.keys()
            assert all(abs(law[k] - expected[k]) < 1e-9 for k in law), seed


def _law(c):
    law = {}
    for key, p in _statevector.record_law(c).items():
        if p > 1e-12:
            law[tuple(int(v) for v in key)] = law.get(tuple(int(v) for v in key), 0) + p
    return law


@pytest.mark.parametrize("q", [3, 5, 7, 65537, 2147483629])
def test_records_fixed_without_noise_against_the_tableau(q):
    for seed in range(12):
        rng = random.Random(seed)
        c = Circuit(4, q)
        states = [rng.choice("ZX") for _ in range(4)]
        for a, s in enumerate(states):
            if s == "X":
                c.add_gate("H", a)
        gates = []
        for _ in range(12):
            a, b = rng.sample(range(4), 2)
            name = rng.choice(["H", "P", "CNOT", "CZ", "MUL"])
            args = (a, b) if name in ("CNOT", "CZ") else (a,)
            params = {"a": rng.randrange(1, q)} if name == "MUL" else {}
            gates.append((name, args, params))
            c.add_gate(name, *args, **params)
            if rng.random() < .4:
                c.add_gate("SWEEP", rng.randrange(4), index=rng.randrange(4), pauli=rng.choice(list(PAULIS)))
        for name, args, params in reversed(gates):
            if name == "MUL":
                params = {"a": pow(params["a"], -1, q)}
            c.add_gate(name if name == "MUL" else name + "_INV", *args, **params)
        for a, s in enumerate(states):
            c.add_gate("M" if s == "Z" else "M_X", a)
        # The powers as MUL, X or Z, MUL, so that a large value needs one Pauli.
        table = np.array([[rng.randrange(q) for _ in range(num_sweep_values(c))] for _ in range(4)], dtype=np.int64)
        table = table.reshape(4, -1)
        ours = sample_measurements(c, table)
        for row, values in zip(ours, table.tolist()):
            real = Circuit(4, q)
            for op in c.operations:
                if op.name != "SWEEP":
                    real.operations.append(op)
                    continue
                s = values[op.params["index"]]
                if s:
                    x, z = PAULIS[op.params["pauli"]]
                    a = op.qudit_index
                    for gate, power, c1, c2 in (("Z", z, pow(s, -1, q), s), ("X", x, s, pow(s, -1, q))):
                        if power:
                            real.add_gate("MUL", a, a=pow(c1, -1, q))
                            real.add_gate(gate if power > 0 else gate + "_INV", a)
                            real.add_gate("MUL", a, a=c1)
            got = Program(real).sample_measurements(1, method="tableau")[0]
            assert got.tolist() == row.tolist(), seed


@pytest.mark.parametrize("q", [2, 3, 5])
def test_the_columns_of_resets(q):
    c = Circuit(2, q)
    c.add_gate("SWEEP", 0, index=0, pauli="X")
    c.add_gate("CNOT", 0, 1)
    c.add_gate("RESET", 0)
    c.add_gate("SWEEP", 0, index=1, pauli="X_INV")
    c.add_gate("M", [0, 1])
    table = np.array(list(np.ndindex(q, q)))
    got = sample_measurements(c, table)
    assert (got == np.stack([table[:, 0], -table[:, 1] % q, table[:, 0]], axis=1)).all()
    assert record_map(c)[3] == (2, 2) and record_map(c, True)[3] == (2, 3)

def _stim_text(rng, n=4, layers=25):
    lines, records = [], 0
    for _ in range(layers):
        a, b = rng.sample(range(n), 2)
        kind = rng.randrange(7)
        if kind < 3:
            lines.append(rng.choice([f"H {a}", f"S {a}", f"CX {a} {b}", f"SQRT_XX {a} {b}", f"C_XYZ {a}"]))
        elif kind < 5:
            k = rng.randrange(5)
            lines.append(rng.choice([f"CX sweep[{k}] {a}", f"CZ sweep[{k}] {a} {b} sweep[1]", f"CY sweep[{k}] {a}",
                                     f"XCZ {a} sweep[{k}]", f"YCZ {a} sweep[{k}]", f"CX sweep[{k}] {a} {a} {b}"]))
        elif kind == 5:
            lines.append(rng.choice([f"R {a}", f"RX {a}", f"X_ERROR(0.1) {a}"]))
        else:
            lines.append(rng.choice([f"M {a}", f"MX {a}", f"MY {a}"]))
            records += 1
    lines += [f"CZ sweep[4] 0", f"M {' '.join(map(str, range(n)))}"]
    records += n
    return "\n".join(lines) + "\n", records


def _kernel(rows):
    """The parities that vanish on every row, over GF(2)."""
    rows = [list(map(int, r)) for r in rows]
    n, pivots, basis = len(rows[0]), [], []
    for r in rows:
        for p, b in zip(pivots, basis):
            if r[p]:
                r = [x ^ y for x, y in zip(r, b)]
        if any(r):
            p = r.index(1)
            basis = [[x ^ y for x, y in zip(b, r)] if b[p] else b for b in basis] + [r]
            pivots.append(p)
    out = []
    for free in set(range(n)) - set(pivots):
        v = [0] * n
        v[free] = 1
        for p, b in zip(pivots, basis):
            v[p] = b[free]
        out.append(v)
    return np.array(out, dtype=int).reshape(-1, n)


def test_equals_stims_converter():
    """Each record is made a detector. Stim's converter then takes the sweep part out of the records."""
    stim = pytest.importorskip("stim")
    fixed = moved = 0
    for seed in range(150):
        rng = random.Random(seed)
        text, records = _stim_text(rng)
        full = stim.Circuit(text + "".join(f"DETECTOR rec[{k - records}]\n" for k in range(records)))
        c = from_stim(text)
        table = np.array([[rng.random() < .5 for _ in range(5)] for _ in range(16)])
        assert num_sweep_values(c) == full.num_sweep_bits == 5
        zeros = np.zeros((16, records), dtype=bool)
        converter = full.compile_m2d_converter()
        reference = converter.convert(measurements=zeros, sweep_bits=np.zeros_like(table), append_observables=False)
        theirs = converter.convert(measurements=zeros, sweep_bits=table, append_observables=False) ^ reference
        # Where a record is random without noise, the two may differ by a stabilizer of the state, which
        # maps the noiseless records onto themselves.
        shots = full.without_noise().compile_sampler(seed=seed).sample(64)
        gap = apply_map(record_map(c), table, 2).astype(bool) ^ theirs
        kernel = _kernel(shots ^ shots[:1])
        assert not (gap.astype(int) @ kernel.astype(int).T % 2).any(), seed
        fixed += len(kernel)
        moved += bool((theirs.astype(int) @ kernel.astype(int).T % 2).any())
    assert fixed > 300 and moved > 50


def test_text_both_ways():
    stim = pytest.importorskip("stim")
    for seed in range(40):
        text, _ = _stim_text(random.Random(seed))
        c = from_stim(text)
        out = to_stim(c)
        assert to_stim(from_stim(out)) == out
        assert stim.Circuit(out).num_sweep_bits == stim.Circuit(text).num_sweep_bits
        assert (_dense(record_map(from_stim(out))) == _dense(record_map(c))).all()
    c = from_stim("CX sweep[3] 0 1 2\nCZ 1 sweep[0]\n", dimension=5)
    assert [(op.name, op.qudit_index) for op in c.operations] == [("SWEEP", 0), ("CNOT", 1), ("SWEEP", 1)]


@pytest.mark.parametrize("line", ["CX 0 sweep[1]", "XCZ sweep[1] 0", "CZ sweep[0] sweep[1]", "CX rec[-1] sweep[0]",
                                  "CX sweep[0]", "CX sweep[x] 0", "CX sweep[16777216] 0", "CX sweep[-1] 0",
                                  "M sweep[0]", "CXSWAP sweep[0] 1", "CX sweep[0] !1"])
def test_refused_lines(line):
    with pytest.raises(ValueError, match="^line 2: "):
        from_stim(f"M 0\n{line}\n")


def test_off_the_gate_and_the_targets_are_refused(monkeypatch):
    monkeypatch.setattr(gatedata, "_SWEEP_VALUES", False)
    with pytest.raises(ValueError, match="Gate SWEEP not found"):
        Circuit(1, 3).add_gate("SWEEP", 0, index=0, pauli="X")
    with pytest.raises(ValueError, match="line 1: CX: sweep.k. targets are refused"):
        from_stim("CX sweep[0] 1\n")


@pytest.mark.parametrize("params", [{}, {"index": 0}, {"index": -1, "pauli": "X"}, {"index": True, "pauli": "X"},
                                    {"index": 0, "pauli": "W"}, {"index": 0, "pauli": "X", "prob": 1}])
def test_bad_parameters(params):
    with pytest.raises(ValueError, match="SWEEP"):
        Circuit(1, 3).add_gate("SWEEP", 0, **params)


def _noisy(q=3, sweep=True):
    c = Circuit(3, q)
    c.add_gate("RESET", [0, 1, 2])
    if sweep:
        c.add_gate("SWEEP", [0, -1], index=1, pauli="X")
    c.add_gate("N1", 0, prob=0.3)
    c.add_gate("CNOT", 0, 1)
    c.add_gate("M", [0, 1, 2])
    c.add_gate("DETECTOR", expr="rec[-2] - rec[-3]")
    c.add_gate("LOGICAL_OBSERVABLE", expr="rec[-2]")
    return c


@pytest.mark.parametrize("q", [2, 3, 65537])
def test_detectors_and_models_do_not_move(q):
    with_gates, plain = _noisy(q), _noisy(q, False)
    models = [DetectorErrorModel.from_circuit(c) for c in (with_gates, plain)]
    assert [(m.probability, m.generators) for m in models[0].mechanisms] == \
        [(m.probability, m.generators) for m in models[1].mechanisms]
    assert models[0].mechanisms[0].source == "N1[d]@5:q0" and models[1].mechanisms[0].source == "N1[d]@3:q0"
    for method in ("frame", "dem"):
        out = []
        for c in (with_gates, plain):
            np.random.seed(3)
            out.append(np.hstack(Program(c).sample_detectors(500, method=method)))
        assert (out[0] == out[1]).all()


@pytest.mark.parametrize("q", [2, 3, 65537])
def test_records_with_noise_keep_the_stream(q):
    c = _noisy(q)
    _columns = np.array([0, 0, 0, 1, 1, 1])        # three RESET columns come first
    table = np.random.default_rng(1).integers(0, q, (700, 2))
    for method in ("frame",) + (("phase_space",) if q > 2 else ()):
        np.random.seed(4)
        random.seed(4)
        plain = Program(without_sweep(c)).sample_measurements(700, method=method)
        np.random.seed(4)
        random.seed(4)
        got = sample_measurements(c, table, method=method, dtype="auto")
        assert (got == (plain + table[:, [1]] * _columns) % q).all()
        assert got.dtype == {2: np.uint8, 3: np.uint8, 65537: np.uint32}[q]
    if q == 2:
        np.random.seed(4)
        packed = sample_measurements(c, table, bit_packed=True)
        np.random.seed(4)
        assert (packed == np.packbits(sample_measurements(c, table).astype(np.uint8), axis=1, bitorder="little")).all()


def test_bad_tables():
    c = _noisy(3)
    for table in (np.zeros((4, 1), int), np.zeros(4, int), np.full((4, 2), 3), np.full((4, 2), -1), np.zeros((4, 2))):
        with pytest.raises(ValueError, match="sweep"):
            sample_measurements(c, table)


def _refusing():
    from sdim import _magic_branches, dem_legacy, magic, wide
    return {
        "simulate": lambda c: Program(c).simulate(), "simulate 5": lambda c: Program(c).simulate(shots=5),
        "tableau": lambda c: Program(c).simulate(shots=2, force_tableau=True),
        "records": lambda c: Program(c).sample_measurements(3),
        "record chunks": lambda c: next(Program(c).iter_measurements(3)),
        "phase space": lambda c: Program(c).sample_measurements(3, method="phase_space"),
        "magic": magic.compile_sampler, "magic model": magic.model,
        "carried": lambda c: _magic_branches.input_state_of(c, [0]),
        "branches": lambda c: _magic_branches.BranchedCircuit(3, 3, 1).add_if(0, c),
        "wide": lambda c: wide.compile_sampler(c, dimension=3, seed=1),
        "legacy": dem_legacy.DetectorErrorModel.from_circuit,
    }


@pytest.mark.parametrize("route", sorted(_refusing()))
def test_every_other_route_refuses_by_name(route):
    with pytest.raises(SweepError, match="does not support SWEEP"):
        _refusing()[route](_noisy())


def test_files_and_pickles(tmp_path):
    c = _noisy()
    write_circuit(c, "c.chp", directory=str(tmp_path))
    for again in (read_circuit(str(tmp_path / "c.chp")), pickle.loads(pickle.dumps(c))):
        assert [(op.name, op.qudit_index, op.params) for op in again.operations] == \
            [(op.name, op.qudit_index, op.params) for op in c.operations]


@pytest.mark.parametrize("gate", ["SWEEP", "X", "CNOT"])
@pytest.mark.parametrize("qudit", [2, 5, -3])
def test_a_gate_outside_the_circuit_is_refused(qudit, gate, monkeypatch):
    """Also where the SWEEP gates are left out: a detector sampler and the error model see none of them."""
    monkeypatch.setattr(gatedata, "_SWEEP_VALUES", True)

    def made(at):
        c = Circuit(2, 3)
        c.add_gate("SWEEP", at if gate == "SWEEP" else 0, index=0, pauli="X")
        if gate == "X":
            c.add_gate("X", at)
        elif gate == "CNOT":
            c.add_gate("CNOT", 0, at)
        c.add_gate("M", [0, 1])
        c.add_gate("DETECTOR", expr="rec[-1]")
        return c

    ways = [lambda c: sample_measurements(c, [[1]]), record_map, lambda c: Program(c).sample_detectors(3),
            lambda c: next(Program(c).iter_detectors(3)), lambda c: Program(c).sample_detectors(3, method="dem"),
            DetectorErrorModel.from_circuit]
    for way in ways:
        way(made(-1))
        with pytest.raises(IndexError, match=f"acts on qudit {qudit}, but the (program|circuit) has 2 qudits"):
            way(made(qudit))
    if gate == "SWEEP":
        with pytest.raises(IndexError, match="SWEEP acts on qudit"):
            without_sweep(made(qudit))
