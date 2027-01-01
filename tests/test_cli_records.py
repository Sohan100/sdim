"""`python -m sdim sample` finds the measurements of a circuit without making its instructions, and writes the same files."""
import os
import random
import subprocess
import sys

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
    for fmt in ("01", "b8", "r8", "hits", "dets", "ptb64") if q == 2 else ("txt", "dets"):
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
def test_composite_stim_records(q, tmp_path):
    from sdim.dem import DetectorErrorModel
    from sdim.stim_io import from_stim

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
    args = ["--in", str(path), *dimension, "--out", str(out)]
    circuit = from_stim(path.read_text(), q)
    assert main(["detect", *args, "--shots", "5"]) == 0
    assert np.array_equal(np.loadtxt(out, dtype=np.int64, ndmin=2), Program(circuit).sample_detectors(5)[0])
    assert main(["analyze_errors", *args]) == 0
    model = DetectorErrorModel.from_circuit(circuit, check_dimension_prime=False)
    assert out.read_text().rstrip("\n") == str(model).rstrip("\n")


@pytest.mark.parametrize("q", (4, 6, 9, 2**31 - 2))
def test_composite_detect_and_analyze_feed_the_sampler(tmp_path, q):
    from sdim._shots import read_shots
    from sdim.dem import DetectorErrorModel
    from sdim.stim_io import from_stim

    path, out, obs = tmp_path / "c.stim", tmp_path / "det", tmp_path / "obs"
    path.write_text("X_ERROR(0.25) 0\nM 0\nDETECTOR rec[-1]\nOBSERVABLE_INCLUDE(0) rec[-1]\n")
    args = ["--in", str(path), "--dimension", str(q)]
    circuit = from_stim(path.read_text(), q)
    with _cli_shots._seeded(8151):
        expected = Program(circuit).sample_detectors(128, dtype="auto")
    for fmt in ("txt", "dets"):
        assert main(["detect", *args, "--out", str(out), "--obs_out", str(obs), "--out_format", fmt,
                     "--seed", "8151", "--shots", "128"]) == 0
        for file, tag, want in zip((out, obs), "DL", expected):
            lines = file.read_text().splitlines()
            if fmt == "txt":
                assert lines == [str(int(v)) for v in want[:, 0]]
            else:
                assert lines == [f"shot {tag}0={v}" if v else "shot" for v in want[:, 0]]
    model = DetectorErrorModel.from_circuit(circuit, check_dimension_prime=False)
    for fmt in ("dem", "qxdem"):
        model_file = tmp_path / ("c." + fmt)
        assert main(["analyze_errors", *args, "--format", fmt, "--out", str(model_file)]) == 0
        got = DetectorErrorModel.read_from_file(str(model_file), check_dimension_prime=False)
        assert str(got) == str(model)
        assert main(["sample_dem", "--in", str(model_file), "--out", str(out), "--obs_out", str(obs),
                     "--shots", "128", "--seed", "71"]) == 0
        det, logical, dropped = model.compile_sampler(seed=71, dtype="auto").sample(128, postselect=())
        assert not dropped and np.any(det)
        assert np.array_equal(read_shots(out, "01", dimension=q, num_detectors=1), det)
        assert np.array_equal(read_shots(obs, "01", dimension=q, num_observables=1), logical)


def test_composite_errors_keep_tags_and_refuse_unsupported_options_before_open(tmp_path, capsys):
    from sdim._tags import TaggedModel

    path, out = tmp_path / "c.stim", tmp_path / "out"
    args = ["--in", str(path), "--dimension", "6", "--out", str(out)]
    path.write_text("X_ERROR[fault](0.25) 0\nM 0\nDETECTOR[check] rec[-1]\n")
    assert main(["analyze_errors", *args, "--keep_tags"]) == 0
    tagged = TaggedModel.read_from_file(out)
    assert "fault" in tagged.parts and tagged.detector_tags == {0: "check"}
    saved = out.read_bytes()
    for option in (["--erasure"], ["--clifford-cutoff", "inf"], ["--clifford-cutoff", "2"]):
        assert main(["analyze_errors", *args, *option]) == 1
        assert "prime" in capsys.readouterr().err
        assert out.read_bytes() == saved
    assert main(["detect", *args, "--shots", "3", "--out_format", "b8"]) == 1
    assert "q = 2" in capsys.readouterr().err and out.read_bytes() == saved
    path.write_text("H 0\nM 0\nDETECTOR rec[-1]\n")
    for verb, more in (("detect", ["--shots", "3"]), ("analyze_errors", [])):
        assert main([verb, *args, *more]) == 4
        assert "not deterministic" in capsys.readouterr().err
        assert out.read_bytes() == saved


@pytest.mark.parametrize("fmt", ([], ["--keep_tags"], ["--format", "qxdem"]))
def test_expectations_are_never_silently_omitted_from_composite_files(tmp_path, capsys, fmt):
    path, out = tmp_path / "c.chp", tmp_path / "out"
    circuit = Circuit(1, 6)
    circuit.add_gate("M", 0)
    circuit.add_gate("DETECTOR", expr="rec[-1]")
    circuit.add_gate("PAULI_EXPECTATION", index=0, pauli="Z0")
    write_circuit(circuit, str(path))
    out.write_text("keep")
    args = ["analyze_errors", "--in", str(path), "--out", str(out), *fmt]
    assert main(args) == 4
    assert "--no-expectations" in capsys.readouterr().err and out.read_text() == "keep"
    assert main([*args, "--no-expectations"]) == 0
    assert out.read_text().startswith("DIMENSION 6\n")


@pytest.mark.parametrize("verb, options", [("analyze_errors", []), ("detect", ["--shots", "2"])])
def test_non_clifford_composite_circuits_do_not_replace_files(tmp_path, capsys, verb, options):
    path, out = tmp_path / "t.stim", tmp_path / "out"
    path.write_text("T 0\nM 0\nDETECTOR rec[-1]\n")
    out.write_text("keep")
    assert main([verb, "--in", str(path), "--dimension", "6", "--out", str(out), *options]) in (2, 3)
    assert "prime" in capsys.readouterr().err
    assert out.read_text() == "keep"


@pytest.mark.parametrize("q", (2, 6, 2**31 - 2))
def test_detect_needs_two_writable_outputs(tmp_path, capsys, q):
    path, out = tmp_path / "c.stim", tmp_path / "det"
    path.write_text("X_ERROR(0.25) 0\nM 0\nDETECTOR rec[-1]\nOBSERVABLE_INCLUDE(0) rec[-1]\n")
    out.write_bytes(b"saved")
    alias = tmp_path / "alias"
    alias.hardlink_to(out)
    args = ["detect", "--in", str(path), "--dimension", str(q), "--shots", "5", "--out", str(out)]
    for other in (out, alias, tmp_path / "missing" / "obs"):
        assert main([*args, "--obs_out", str(other)]) == 1
        error = capsys.readouterr().err
        assert ("two files" if other.exists() else "missing") in error
        assert out.read_bytes() == alias.read_bytes() == b"saved"
        assert not list(tmp_path.glob(".sdim-*.tmp"))
    assert not main([*args, "--obs_out", str(tmp_path / "obs")])
    assert out.read_bytes() == alias.read_bytes() != b"saved"       # written through each link


@pytest.mark.parametrize("q", (2, 3, 6))
@pytest.mark.parametrize("verb", ("detect", "analyze_errors"))
def test_refused_outputs_are_named(tmp_path, capsys, verb, q):
    """The message has the path of the command and not that of a temporary file."""
    path = tmp_path / "c.stim"
    path.write_text("X_ERROR(0.25) 0\nM 0\nDETECTOR rec[-1]\nOBSERVABLE_INCLUDE(0) rec[-1]\n")
    args = [verb, "--in", str(path), "--dimension", str(q)] + (["--shots", "5"] if verb == "detect" else [])
    for out in (tmp_path, tmp_path / "missing" / "out", "", f"{tmp_path / 'new'}{os.sep}"):
        assert main([*args, "--out", str(out)]) == 1
        error = capsys.readouterr().err
        assert f"cannot write {out}: " in error and ".sdim-" not in error
    assert list(tmp_path.iterdir()) == [path]


@pytest.mark.parametrize("q", (2, 3, 6))
@pytest.mark.parametrize("verb", ("detect", "analyze_errors"))
@pytest.mark.parametrize("call", ("open", "replace"))
def test_writable_file_that_cannot_be_replaced(tmp_path, monkeypatch, verb, q, call):
    """Its folder takes no new file, or it is a mount point or the file of somebody else in a folder like /tmp."""
    path, out, obs, expected = (tmp_path / name for name in ("c.stim", "out", "obs", "expected"))
    path.write_text("X_ERROR(0.25) 0\nM 0\nDETECTOR rec[-1]\nOBSERVABLE_INCLUDE(0) rec[-1]\n")
    args = [verb, "--in", str(path), "--dimension", str(q)] + (["--shots", "50", "--seed", "3"] if verb == "detect" else [])
    assert not main([*args, "--out", str(expected)])

    def refuse(name, *args, **kwargs):
        if ".sdim-" in str(name):
            raise PermissionError(13, "Permission denied", str(name))
        return before(name, *args, **kwargs)

    before = getattr(os, call)
    monkeypatch.setattr(os, call, refuse)
    out.write_bytes(b"longer than what comes now" * 100)
    obs.write_bytes(b"old")
    assert not main([*args, "--out", str(out), *(["--obs_out", str(obs)] if verb == "detect" else [])])
    assert out.read_bytes() == expected.read_bytes() and (verb != "detect" or obs.read_bytes() != b"old")
    assert not list(tmp_path.glob(".sdim-*.tmp"))


@pytest.mark.skipif(not os.path.exists("/dev/full"), reason="needs /dev/full")
@pytest.mark.parametrize("verb", ("detect", "analyze_errors"))
def test_a_full_disk_gives_one_line(tmp_path, verb):
    path = tmp_path / "c.stim"
    path.write_text("X_ERROR(0.25) 0\nM 0\nDETECTOR rec[-1]\n")
    args = [sys.executable, "-m", "sdim", verb, "--in", str(path), "--out", "/dev/full"]
    done = subprocess.run(args + (["--shots", "5"] if verb == "detect" else []), capture_output=True, text=True)
    assert done.returncode == 1 and done.stderr.count("\n") == 1 and "No space left" in done.stderr


@pytest.mark.parametrize("verb", ("detect", "analyze_errors"))
def test_write_failure_preserves_prior_contents(tmp_path, monkeypatch, capsys, verb):
    from sdim import __main__ as cli

    path, out, obs = tmp_path / "c.stim", tmp_path / "out", tmp_path / "obs"
    path.write_text("X_ERROR(0.25) 0\nM 0\nDETECTOR rec[-1]\nOBSERVABLE_INCLUDE(0) rec[-1]\n")
    out.write_bytes(b"saved")
    obs.write_bytes(b"old obs")
    args = [verb, "--in", str(path), "--dimension", "6", "--out", str(out)]
    if verb == "detect":
        batches = cli._batches

        def interrupted(circuit, args):
            yield from batches(circuit, args)
            raise OSError("interrupted")

        monkeypatch.setattr(cli, "_batches", interrupted)
        args.extend(["--obs_out", str(obs), "--shots", "10"])
    else:
        def interrupted_file(file, mode="r", *args, **kwargs):
            if mode != "wb":
                return open(file, mode, *args, **kwargs)
            with open(file, mode) as stream:
                stream.write(b"partial")
            raise OSError("interrupted")

        monkeypatch.setattr(cli, "open", interrupted_file, raising=False)
    assert main(args) == 1
    assert "interrupted" in capsys.readouterr().err
    assert out.read_bytes() == b"saved"
    assert obs.read_bytes() == b"old obs"
    assert not list(tmp_path.glob(".sdim-*.tmp"))


def test_both_streams_close_before_either_file_is_replaced(tmp_path, monkeypatch, capsys):
    from contextlib import contextmanager

    from sdim import __main__ as cli

    path, out, obs = tmp_path / "c.stim", tmp_path / "det", tmp_path / "obs"
    path.write_text("X_ERROR(0.25) 0\nM 0\nDETECTOR rec[-1]\nOBSERVABLE_INCLUDE(0) rec[-1]\n")
    out.write_bytes(b"saved")
    obs.write_bytes(b"old obs")
    opened = []

    @contextmanager
    def close_error(file, mode="r", *args, **kwargs):
        with open(file, mode, *args, **kwargs) as stream:
            if mode == "wb":
                opened.append(stream)
            yield stream
        if opened and stream is opened[0]:
            raise OSError("detector close failed")

    monkeypatch.setattr(cli, "open", close_error, raising=False)
    assert main(["detect", "--in", str(path), "--dimension", "6", "--out", str(out),
                 "--obs_out", str(obs), "--shots", "10"]) == 1
    assert "detector close failed" in capsys.readouterr().err
    assert out.read_bytes() == b"saved"
    assert obs.read_bytes() == b"old obs"
    assert not list(tmp_path.glob(".sdim-*.tmp"))
