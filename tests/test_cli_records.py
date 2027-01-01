"""`python -m sdim sample` finds the measurements of a circuit without making its instructions, and writes the same files."""
import random

import numpy as np
import pytest

from sdim import Circuit, Program, _backend, _cli_shots, read_circuit, write_circuit
from sdim.__main__ import main
from sdim._shots import write_shots
from sdim.circuit import _OperationStore

TEXTS = {
    "loops": "R 0 1\nREPEAT 30 {\nH 0\nCX 0 1\nDEPOLARIZE2(0.1) 0 1\nMR 1\nMX 0\nR 1\n}\nM 0 1\n",
    "no resets": "H 0\nCX 0 1\nDEPOLARIZE1(0.1) 0 1\nM 0 1\n",
    "no records": "R 0\nH 0\n",
    "no gates": "",
    "unused": "REPEAT 2 {\nMR 0\nTICK\n}\nQUBIT_COORDS(1) 0\nDETECTOR rec[-1]\n",
    "sweep": "R 0 1\nCX sweep[0] 0\nM 0\nMR 1\n",
    "feedback": "R 0 1\nH 0\nM 0\nCX rec[-1] 1\nMR 1\nM 1\n",
}


def written(tmp_path, *args) -> tuple:
    out = tmp_path / "out"
    out.unlink(missing_ok=True)
    code = main(["sample", *map(str, args), "--out", str(out)])
    return code, out.read_bytes() if out.exists() else None


@pytest.mark.parametrize("q", [2, 3, 257])
@pytest.mark.parametrize("name", TEXTS)
def test_files_equal_those_of_the_instructions(name, q, tmp_path, monkeypatch):
    path = tmp_path / "c.stim"
    path.write_text(TEXTS[name])
    formats = ("01", "b8", "dets", "ptb64") if q == 2 else ("01", "dets")
    calls = [("--in", path, "--dimension", q, "--shots", shots, "--seed", 7, "--out_format", fmt)
             for shots in (0, 64, 1024) for fmt in formats]
    got = [written(tmp_path, *call) for call in calls]
    monkeypatch.setattr(_cli_shots, "_records_of", lambda circuit: None)
    assert got == [written(tmp_path, *call) for call in calls]
    assert got[0][0] == 0 or name in ("sweep", "feedback")


def test_files_of_chp(tmp_path, monkeypatch):
    rng = random.Random(3)
    for q in 2, 3, 4, 6, 65537:
        c = Circuit(3, q)
        for _ in range(60):
            gate = rng.choice(["H", "P", "CNOT", "M", "RESET", "M_X", "N1"])
            qudits = rng.sample(range(3), 2 if gate == "CNOT" else 1)
            c.add_gate(gate, *qudits, **({"prob": 0.2, "noise_channel": "d"} if gate == "N1" else {}))
        path = tmp_path / "c.chp"
        write_circuit(c, str(path))
        call = "--in", path, "--shots", 200, "--seed", 11, "--out_format", "dets"
        got = written(tmp_path, *call)
        with monkeypatch.context() as patch:
            patch.setattr(_cli_shots, "_records_of", lambda circuit: None)
            assert got == written(tmp_path, *call) and got[0] == 0


@pytest.mark.parametrize("q", [2, 3, 4, 6, 257, 65537])
def test_files_have_the_measured_columns_of_the_samples(q, tmp_path):
    rng = random.Random(q)
    for case in range(6):
        c = Circuit(4, q)
        for _ in range(40):
            gate = rng.choice(["H", "P", "CNOT", "M", "RESET", "M_X", "N1"])
            qudits = rng.sample(range(4), 2 if gate == "CNOT" else 1)
            c.add_gate(gate, *qudits, **({"prob": 0.2, "noise_channel": "d"} if gate == "N1" else {}))
        path = tmp_path / "c.chp"
        write_circuit(c, str(path))
        c = read_circuit(str(path))
        measured = [name != "RESET" for name in (op.name for op in c.operations) if name in ("M", "M_X", "RESET")]
        with _cli_shots._seeded(case):
            rows = Program(c).sample_measurements(1088, dtype="auto")[:, np.array(measured, bool)]
        for fmt in ("01", "b8", "ptb64") if q == 2 else ("dets",):
            code, data = written(tmp_path, "--in", path, "--shots", 1088, "--seed", case, "--out_format", fmt)
            write_shots(tmp_path / "own", rows, fmt, num_measurements=rows.shape[1], dimension=q)
            assert code == 0 and data == (tmp_path / "own").read_bytes(), (case, fmt)


def test_refusals_stay(tmp_path, capsys, monkeypatch):
    path = tmp_path / "c.stim"
    path.write_text("H 0\nT 0\nM 0\n")
    told = []
    for way in _cli_shots._records_of, lambda circuit: None:
        monkeypatch.setattr(_cli_shots, "_records_of", way)
        told.append((written(tmp_path, "--in", path, "--shots", 3), capsys.readouterr().err))
    assert told[0] == told[1] and told[0][0][0] != 0


@pytest.mark.skipif(not _backend.native_available(), reason="needs the extension")
def test_no_instruction_is_made(tmp_path, monkeypatch):
    path = tmp_path / "c.stim"
    path.write_text(TEXTS["loops"])
    monkeypatch.setattr(_cli_shots, "_gate_ids", lambda circuit: pytest.fail("the instructions are made"))
    monkeypatch.setattr(_OperationStore, "materialize", lambda *args: pytest.fail("the instructions are made"))
    assert written(tmp_path, "--in", path, "--shots", 100)[0] == 0


PIECES = ("R 0 1 2\nREPEAT 40 {\nDEPOLARIZE1(0.1) 0 1 2\nCX 0 1 1 2\nMR 1\nDETECTOR rec[-1]\nM 2\n}\nM 0\n"
          "OBSERVABLE_INCLUDE(0) rec[-1]\nOBSERVABLE_INCLUDE(1) rec[-2]\n")


@pytest.mark.parametrize("q", [2, 3, 4, 6, 257, 65537])
def test_files_do_not_depend_on_the_pieces(q, tmp_path, monkeypatch):
    path = tmp_path / ("c.chp" if q in (4, 6) else "c.stim")            # Exercise composite .chp files too.
    path.write_text(PIECES)
    if q in (4, 6):
        c = Circuit(3, q)
        for _ in range(40):
            c.add_gate("N1", 0, prob=0.2, noise_channel="d")
            c.add_gate("CNOT", 0, 1)
            c.add_gate("M", 1)
            c.add_gate("RESET", 1)
        write_circuit(c, str(path))
    formats = ("01", "b8", "r8", "hits", "dets", "ptb64") if q == 2 else ("01", "dets")
    calls = [["sample", "--in", path, "--shots", 3200, "--seed", 5, "--out_format", fmt] for fmt in formats]
    for fmt in ("01", "b8", "r8", "hits", "dets", "ptb64") if q == 2 else () if q in (4, 6) else ("txt", "dets"):   # detect refuses composite q
        calls.append(["detect", "--in", path, "--shots", 3200, "--seed", 5, "--out_format", fmt, "--obs_out", tmp_path / "obs"])

    def files():
        found = []
        for call in calls:
            (tmp_path / "obs").write_bytes(b"")
            call = [*call, "--out", tmp_path / "out", *(() if q in (4, 6) else ("--dimension", q))]
            assert main([*map(str, call)]) == 0
            found.append(((tmp_path / "out").read_bytes(), (tmp_path / "obs").read_bytes()))
        return found
    got = files()
    monkeypatch.setattr(_cli_shots, "_PIECE_BYTES", 1)
    asked = []
    for name in "iter_measurements", "iter_detectors":
        def counted(self, shots, *, _made=getattr(Program, name), **options):
            asked.append(options["chunk_size"])
            return _made(self, shots, **options)
        monkeypatch.setattr(Program, name, counted)
    assert files() == got and asked == [1024] * len(calls)
    with _backend._without_native():
        assert files() == got


def test_lines_of_bits():
    native = _backend._native()
    if native is None:
        pytest.skip("this is a function of the extension")
    rng = np.random.default_rng(1)
    for shape in ((0, 3), (3, 0), (1, 1), (5, 31), (7, 64), (9, 1027)):
        rows = rng.integers(0, 2, shape, np.uint8)
        assert native.shots_lines(rows) == b"".join(b"%s\n" % "".join(map(str, row)).encode() for row in rows.tolist())


@pytest.mark.parametrize("q", (4, 6, 9, 2147483646))
def test_composite_stim_records(q, tmp_path, capsys):
    path = tmp_path / "c.stim"
    path.write_text("X 0\nH 0\nS 0\nS_DAG 0\nMX 0\nH 0\nM 0\nDETECTOR rec[-1]\n")
    raw, out, ref = tmp_path / "records", tmp_path / "out", tmp_path / "expected"
    dimension = ["--dimension", str(q)]
    records = np.tile([1, q - 1], (5, 1))
    assert main(["sample", "--in", str(path), *dimension, "--shots", "5", "--out", str(raw)]) == 0
    write_shots(ref, records, "01", num_measurements=2, dimension=q)
    assert raw.read_bytes() == ref.read_bytes()
    files = ["--circuit", str(path), *dimension, "--in", str(raw), "--out", str(out)]
    assert main(["convert", *files, "--types", "M", "--out_format", "dets"]) == 0
    write_shots(ref, records, "dets", num_measurements=2, dimension=q)
    assert out.read_bytes() == ref.read_bytes()
    assert main(["m2d", *files]) == 0
    write_shots(ref, np.zeros((5, 1), dtype=np.int64), "01", num_detectors=1, dimension=q)
    assert out.read_bytes() == ref.read_bytes()
    assert main(["m2d", *files, "--skip_reference_sample"]) == 0
    write_shots(ref, np.full((5, 1), q - 1), "01", num_detectors=1, dimension=q)
    assert out.read_bytes() == ref.read_bytes()
    for verb, args in (("detect", ["--shots", "5"]), ("analyze_errors", [])):
        assert main([verb, "--in", str(path), *dimension, *args, "--out", str(out)]) == 1
        message = capsys.readouterr().err
        assert verb in message and "prime" in message and f"q = {q}" in message
        assert out.read_bytes() == ref.read_bytes()
