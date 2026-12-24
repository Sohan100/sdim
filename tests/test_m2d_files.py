"""
The converter with sweep values, with feedback that did not run, and from file to file: against Stim at q = 2 and
against tableau shots of the same circuit at q = 3, 5 and 257.
"""
import io
import random

import numpy as np
import pytest

import sdim.gatedata as gatedata
from sdim import Circuit, Program, _backend, _m2d, _shots
from sdim._feedback_rewrite import FeedbackProgram
from sdim._m2d import compile_m2d_converter
from sdim._shots import ShotFileError, read_shots, write_shots
from sdim.stim_io import from_stim

PAULIS = ("X", "X_INV", "Z", "Z_INV")


@pytest.fixture(autouse=True)
def switches_on(monkeypatch):
    """Sweep values and tags are off in the library. These tests turn them on."""
    monkeypatch.setattr(gatedata, "_SWEEP_VALUES", True)
    monkeypatch.setattr(gatedata, "_TAGS", True)


@pytest.fixture(params=["native", "python"])
def backend(request, monkeypatch):
    if request.param == "native" and _backend._native() is None:
        pytest.skip("no extension")
    if request.param == "python":
        monkeypatch.setattr(_backend, "_native", lambda: None)


def _steps(rng, q, n=3, length=30):
    """Random gates, measurements, sweep Paulis and record Paulis, as (kind, args)."""
    steps, records = [], 0
    for _ in range(length):
        r = rng.random()
        if r < 0.3:
            steps.append((rng.choice(["H", "H_INV", "P", "X", "Z"]), (rng.randrange(n),)))
        elif r < 0.45:
            steps.append((rng.choice(["CNOT", "CNOT_INV", "CZ", "SWAP"]), tuple(rng.sample(range(n), 2))))
        elif r < 0.65:
            steps.append((rng.choice(["M", "M", "M_X"]), (rng.randrange(n),)))
            records += 1
        elif r < 0.72:
            steps.append(("RESET", (rng.randrange(n),)))
        elif r < 0.85:
            steps.append(("sweep", (rng.randrange(4), rng.choice(PAULIS), rng.randrange(n))))
        elif records:
            steps.append(("feedback", (rng.randrange(records), rng.choice(PAULIS), rng.randrange(n))))
    steps.append(("M", (0,)))
    return steps


def _circuit(steps, q, n=3, *, sweep=None, feedback=True):
    """
    The circuit of the steps.  With `sweep`, a row of sweep values, each sweep step is that many Paulis.  Without
    feedback the record Paulis are left out, which is what a device that skips them runs.
    """
    circuit = Circuit(n, q)
    for kind, args in steps:
        if kind == "sweep":
            index, pauli, qudit = args
            if sweep is None:
                circuit.add_gate("SWEEP", qudit, index=index, pauli=pauli)
            else:
                for _ in range(int(sweep[index])):
                    circuit.add_gate(pauli, qudit)
        elif kind == "feedback":
            record, pauli, qudit = args
            if feedback:
                gate = {"X": "CNOT", "X_INV": "CNOT_INV", "Z": "CZ", "Z_INV": "CZ_INV"}[pauli]
                circuit.add_gate(gate, f"rec[{record}]", qudit)
        else:
            circuit.add_gate(kind, *args)
    return circuit


def _records(circuit, seed, shots=1):
    """The M and M_X records of noiseless shots, from the frame sampler."""
    random.seed(seed)
    np.random.seed(seed)
    feedback = any(op.gate_id == 33 for op in circuit.operations)
    rows = (FeedbackProgram if feedback else Program)(circuit).sample_measurements(shots)
    columns = [op.gate_id for op in circuit.operations if op.gate_id in (14, 15, 16)]
    return np.asarray(rows, dtype=np.int64)[:, [gate != 16 for gate in columns]]


def _null_space(rows, p):
    """A basis of the v with rows @ v = 0 mod p."""
    rows = [list(map(int, r)) for r in rows]
    width = len(rows[0])
    pivots, rank = [], 0
    for column in range(width):
        pivot = next((i for i in range(rank, len(rows)) if rows[i][column] % p), None)
        if pivot is None:
            continue
        rows[rank], rows[pivot] = rows[pivot], rows[rank]
        inverse = pow(rows[rank][column], -1, p)
        rows[rank] = [v * inverse % p for v in rows[rank]]
        for i in range(len(rows)):
            if i != rank and rows[i][column]:
                factor = rows[i][column]
                rows[i] = [(a - factor * b) % p for a, b in zip(rows[i], rows[rank])]
        pivots.append(column)
        rank += 1
    out = []
    for free in sorted(set(range(width)) - set(pivots)):
        v = [0] * width
        v[free] = 1
        for i, column in enumerate(pivots):
            v[column] = -rows[i][free] % p
        out.append(v)
    return out


def _with_detectors(steps, q):
    """The steps' circuit, with a detector for each sum of records that a noiseless shot without sweeps fixes."""
    circuit = _circuit(steps, q, sweep=[0] * 4)
    shots = _records(circuit, 0, 64)
    basis = _null_space((shots - shots[0]) % q, q)
    full = _circuit(steps, q)
    for v in basis:
        terms = " + ".join(f"{c}*rec[{k - len(v)}]" for k, c in enumerate(v) if c)
        full.add_gate("DETECTOR", expr=terms)
    return full, basis


@pytest.mark.parametrize("q", [2, 3, 5, 257])
def test_detectors_are_zero_on_noiseless_shots(backend, q):
    """A shot of the circuit with its sweep Paulis written out has no detection events, with or without feedback."""
    checked = 0
    for seed in range(20):
        rng = random.Random(seed)
        steps = _steps(rng, q)
        full, basis = _with_detectors(steps, q)
        if not basis:
            continue
        converter = compile_m2d_converter(full)
        skipped = compile_m2d_converter(full, ran_without_feedback=True)
        table = np.array([[rng.randrange(min(q, 4)) for _ in range(converter.num_sweep_bits)] for _ in range(4)],
                         dtype=np.int64).reshape(4, converter.num_sweep_bits)
        for with_feedback, each in ((True, converter), (False, skipped)):
            rows = np.array([_records(_circuit(steps, q, sweep=np.pad(row, (0, 4 - len(row))),
                                               feedback=with_feedback), seed + 100 + k)[0]
                             for k, row in enumerate(table)])
            detectors, _ = each.convert(rows, sweep_bits=table)
            assert not detectors.any(), (seed, with_feedback)
            checked += detectors.size
    assert checked > 200


def _stim_text(rng, n=3, length=30):
    lines, records = [], 0
    for _ in range(length):
        r = rng.random()
        a, b = rng.sample(range(n), 2)
        if r < 0.25:
            lines.append(f"{rng.choice(['H', 'S', 'X', 'SQRT_X'])} {a}")
        elif r < 0.45:
            lines.append(f"{rng.choice(['CX', 'CZ', 'SWAP'])} {a} {b}")
        elif r < 0.65:
            lines.append(f"{rng.choice(['M', 'MR', 'MX'])} {a}")
            records += 1
        elif r < 0.75:
            lines.append(f"X_ERROR(0.3) {a}")
        elif r < 0.87:
            lines.append(f"{rng.choice(['CX', 'CY', 'CZ'])} sweep[{rng.randrange(5)}] {a}")
        elif records:
            lines.append(f"{rng.choice(['CX', 'CY', 'CZ'])} rec[-{rng.randrange(records) + 1}] {a}")
    lines += ["CX sweep[4] 0", "M 0 1 2"]
    return "\n".join(lines) + "\n", records + 3


def test_equals_stim_with_sweeps_and_inlined_feedback():
    stim = pytest.importorskip("stim")
    compared = 0
    for seed in range(120):
        rng = random.Random(seed)
        text, records = _stim_text(rng)
        base = stim.Circuit(text)
        shots = base.without_noise().compile_sampler(seed=seed).sample(64).astype(np.int64)
        basis = _null_space(shots ^ shots[0], 2)
        if not basis:
            continue
        detectors = "".join("DETECTOR " + " ".join(f"rec[{k - records}]" for k, c in enumerate(v) if c) + "\n"
                            for v in basis)
        full = stim.Circuit(text + detectors + f"OBSERVABLE_INCLUDE(1) rec[-{records}]\n")
        data = np.array([[rng.random() < 0.5 for _ in range(records)] for _ in range(32)])
        table = np.array([[rng.random() < 0.5 for _ in range(5)] for _ in range(32)])
        for without in (False, True):
            theirs = (full.with_inlined_feedback() if without else full).compile_m2d_converter()
            expected = theirs.convert(measurements=data, sweep_bits=table, append_observables=True)
            ours = compile_m2d_converter(from_stim(str(full)), ran_without_feedback=without)
            assert ours.num_sweep_bits == full.num_sweep_bits
            got = ours.convert(data, sweep_bits=table, append_observables=True)
            # The observable may be random without noise, and then it has no value to compare.
            np.testing.assert_array_equal(got[:, :len(basis)], expected[:, :len(basis)], err_msg=f"{seed} {without}")
            compared += expected[:, :len(basis)].size
    assert compared > 5000


FILE_CIRCUIT = """
CX sweep[0] 0
CX sweep[2] 1
CX 0 2
M 0 1 2
DETECTOR rec[-3] rec[-1]
DETECTOR rec[-2]
DETECTOR rec[-1]
OBSERVABLE_INCLUDE(0) rec[-2]
"""


@pytest.mark.parametrize("q", [2, 3, 5, 257])
@pytest.mark.parametrize("fmt", _shots.FORMATS)
def test_convert_file_equals_convert_in_blocks(tmp_path, monkeypatch, backend, q, fmt):
    monkeypatch.setattr(_m2d, "_FILE_CELLS", 700)       # blocks of 64 shots
    circuit = from_stim(FILE_CIRCUIT, q)
    converter = compile_m2d_converter(circuit)
    rng = np.random.default_rng(q)
    shots = 64 * 5 if fmt == "ptb64" else 301
    data = rng.integers(0, q, (shots, 3))
    sweep = rng.integers(0, q, (shots, 3))
    paths = {name: str(tmp_path / name) for name in ("m", "s", "d", "o", "all")}
    write_shots(paths["m"], data, fmt, num_measurements=3, dimension=q)
    write_shots(paths["s"], sweep, fmt, num_measurements=3, dimension=q)
    converter.convert_file(measurements_filepath=paths["m"], measurements_format=fmt, sweep_bits_filepath=paths["s"],
                           sweep_bits_format=fmt, detection_events_filepath=paths["d"],
                           detection_events_format=fmt, obs_out_filepath=paths["o"], obs_out_format=fmt)
    detectors, observables = converter.convert(data, sweep_bits=sweep)
    got = read_shots(paths["d"], fmt, num_detectors=3, dimension=q)
    np.testing.assert_array_equal(got, detectors)
    np.testing.assert_array_equal(read_shots(paths["o"], fmt, num_observables=1, dimension=q), observables)
    converter.convert_file(measurements_filepath=paths["m"], measurements_format=fmt,
                           detection_events_filepath=paths["all"], detection_events_format=fmt,
                           append_observables=True)
    np.testing.assert_array_equal(read_shots(paths["all"], fmt, num_detectors=3, num_observables=1, dimension=q),
                                  converter.convert(data, append_observables=True))


# Stim's converter refuses ptb64, so there is nothing to compare with.
@pytest.mark.parametrize("fmt", ["01", "b8", "r8", "hits", "dets"])
def test_convert_file_bytes_equal_stims(tmp_path, fmt):
    stim = pytest.importorskip("stim")
    theirs = stim.Circuit(FILE_CIRCUIT).compile_m2d_converter()
    ours = compile_m2d_converter(from_stim(FILE_CIRCUIT))
    rng = np.random.default_rng(1)
    write_shots(tmp_path / "m", rng.integers(0, 2, (192, 3)), fmt, num_measurements=3)
    write_shots(tmp_path / "s", rng.integers(0, 2, (192, 3)), fmt, num_measurements=3)
    files = {}
    for name, converter in (("stim", theirs), ("sdim", ours)):
        converter.convert_file(measurements_filepath=str(tmp_path / "m"), measurements_format=fmt,
                               sweep_bits_filepath=str(tmp_path / "s"), sweep_bits_format=fmt,
                               detection_events_filepath=str(tmp_path / f"d_{name}"), detection_events_format=fmt,
                               obs_out_filepath=str(tmp_path / f"o_{name}"), obs_out_format=fmt)
        files[name] = (tmp_path / f"d_{name}").read_bytes(), (tmp_path / f"o_{name}").read_bytes()
    assert files["sdim"] == files["stim"]


@pytest.mark.parametrize("sweeps", [2, 4, 100])
@pytest.mark.parametrize("q", [2, 3])
def test_a_wrong_number_of_sweep_shots_leaves_the_outputs(tmp_path, monkeypatch, sweeps, q):
    monkeypatch.setattr(_m2d, "_FILE_CELLS", 1)
    converter = compile_m2d_converter(from_stim(FILE_CIRCUIT, q))
    write_shots(tmp_path / "m", np.zeros((3, 3), int), "01", num_measurements=3, dimension=q)
    write_shots(tmp_path / "s", np.zeros((sweeps, 3), int), "01", num_measurements=3, dimension=q)
    (tmp_path / "d").write_text("old")
    with pytest.raises(ShotFileError, match="(more|fewer) shots"):
        converter.convert_file(measurements_filepath=tmp_path / "m", sweep_bits_filepath=tmp_path / "s",
                               detection_events_filepath=tmp_path / "d", obs_out_filepath=tmp_path / "o")
    assert (tmp_path / "d").read_text() == "old" and not (tmp_path / "o").exists()
    assert sorted(p.name for p in tmp_path.iterdir()) == ["d", "m", "s"]


def test_convert_file_refusals_and_streams(tmp_path):
    converter = compile_m2d_converter(from_stim(FILE_CIRCUIT))
    (tmp_path / "m").write_text("000\n01x\n")
    with pytest.raises(ShotFileError, match="line 2"):
        converter.convert_file(measurements_filepath=tmp_path / "m", detection_events_filepath=tmp_path / "d")
    assert not (tmp_path / "d").exists()
    with pytest.raises(ValueError, match="over its input"):
        converter.convert_file(measurements_filepath=tmp_path / "m", detection_events_filepath=tmp_path / "m")
    with pytest.raises(ValueError, match="two files"):
        converter.convert_file(measurements_filepath=tmp_path / "m", detection_events_filepath=tmp_path / "d",
                               obs_out_filepath=tmp_path / "d")
    out = io.BytesIO()
    converter.convert_file(measurements_filepath=io.BytesIO(b"100\n"), detection_events_filepath=out)
    assert out.getvalue() == b"100\n"


def test_memory_does_not_grow_with_the_shots(tmp_path):
    tracemalloc = pytest.importorskip("tracemalloc")
    converter = compile_m2d_converter(from_stim(FILE_CIRCUIT))
    peaks = []
    for shots in (1_000_000, 8_000_000):
        write_shots(tmp_path / "m", np.zeros((shots, 3), np.uint8), "b8", num_measurements=3)
        tracemalloc.start()
        converter.convert_file(measurements_filepath=tmp_path / "m", measurements_format="b8",
                               detection_events_filepath=tmp_path / "d", detection_events_format="b8")
        peaks.append(tracemalloc.get_traced_memory()[1])
        tracemalloc.stop()
        assert (tmp_path / "d").stat().st_size == shots
    assert peaks[1] < 1.5 * peaks[0] < 100e6


def test_repr():
    circuit = from_stim(FILE_CIRCUIT)
    assert repr(compile_m2d_converter(circuit)) == (
        "M2DConverter(dimension=2, num_measurements=3, num_sweep_bits=3, num_detectors=3, num_observables=1)")
    assert repr(compile_m2d_converter(circuit, skip_reference_sample=True)).endswith(", skip_reference_sample=True)")
