"""
Failing inputs found in a review of the command line, the Stim reader and the .chp reader.

Each test states the expected behaviour. The command line maps a circuit that cannot be read to
exit code 2, a refused circuit to 3, a circuit with no detector error model to 4 and anything else
to 1, and prints a one-line message instead of a traceback (sdim/__main__.py).
"""
import subprocess
import sys

import pytest

from sdim.__main__ import main
from sdim.stim_io import from_stim


def _run(capsys, argv):
    code = main(argv)
    err = capsys.readouterr().err
    return code, err


# --- the dimension of a Stim circuit ------------------------------------------------------------

@pytest.mark.parametrize("dimension", [0, 1, -3])
def test_from_stim_refuses_a_dimension_below_two(dimension):
    # Check before reading any noise, including the division by q for full mixing.
    with pytest.raises(ValueError, match="prime|greater than 1"):
        from_stim("R 0\nX_ERROR(0.1) 0\nM 0\nDETECTOR rec[-1]\n", dimension)


@pytest.mark.parametrize("dimension", ["-1", "0", "1", str(2 ** 31)])
def test_cli_refuses_an_invalid_dimension_before_reading_noise(tmp_path, capsys, dimension):
    path = tmp_path / "c.stim"
    path.write_text("R 0\nX_ERROR(0.1) 0\nM 0\nDETECTOR rec[-1]\n")
    code, err = _run(capsys, ["detect", "--in", str(path), "--shots", "2", "--dimension", dimension])
    assert code == 1
    assert "--dimension" in err and "between 2 and 2147483647" in err


# --- a measurement record on a .chp gate line that takes none -----------------------------------

@pytest.mark.parametrize("line", ["M 0\nDETECTOR rec[-1]", "H rec[-1]", "M 0\nSWAP rec[-1] 0", "M rec[0]"])
def test_read_circuit_names_the_line_of_a_misplaced_record(tmp_path, line):
    # read_circuit raises a bare TypeError ("'str' object cannot be interpreted as an integer") with no
    # file name or line. Its docstring promises a ValueError for a gate line that add_gate rejects.
    from sdim.circuit_io import read_circuit

    path = tmp_path / "c.chp"
    path.write_text(f"#\nd 3\n{line}\n")
    with pytest.raises(ValueError, match="gate line"):
        read_circuit(str(path))


def test_cli_reports_a_misplaced_record_in_a_chp_file_as_a_parse_error(tmp_path, capsys):
    # The TypeError escapes main(): a traceback and exit code 1 instead of exit code 2.
    path = tmp_path / "c.chp"
    path.write_text("#\nd 3\nM 0\nDETECTOR rec[-1]\n")
    code, err = _run(capsys, ["analyze_errors", "--in", str(path)])
    assert code == 2
    assert "rec[-1]" in err


# --- a Pauli controlled by a record that does not exist -----------------------------------------

def _feedback_before_any_record(q):
    from sdim import Circuit

    circuit = Circuit(1, q)
    circuit.add_gate("CNOT", "rec[-1]", 0)
    circuit.add_gate("M", 0)
    circuit.add_gate("DETECTOR", expr="rec[-1]")
    return circuit


@pytest.mark.parametrize("q", [2, 3])
def test_feedback_on_a_missing_record_is_a_value_error(q):
    # A DETECTOR on a missing record raises ValueError ("no measurement comes before it"). The same
    # mistake in a FEEDBACK raises IndexError from sdim._magic_feedback, which no caller expects.
    import sdim.magic as magic

    with pytest.raises(ValueError, match="rec"):
        magic.to_dem(_feedback_before_any_record(q))


def test_cli_reports_feedback_on_a_missing_record_without_a_traceback(tmp_path, capsys):
    # The .chp line 'CNOT rec[-1] 0' before any measurement reads fine, then the IndexError escapes
    # main(): a traceback and exit code 1.
    path = tmp_path / "c.chp"
    path.write_text("#\nd 3\nCNOT rec[-1] 0\nM 0\nDETECTOR expr=\"rec[-1]\"\n")
    code, err = _run(capsys, ["analyze_errors", "--in", str(path)])
    assert code in (2, 3)
    assert "rec[-1]" in err


# --- a flip probability above 1/2 at q = 2 ------------------------------------------------------

@pytest.mark.parametrize("text", ["R 0\nX_ERROR(0.7) 0\nM 0\nDETECTOR rec[-1]\n",
                                  "R 0\nM(0.6) 0\nDETECTOR rec[-1]\n",
                                  "R 0 1 2\nE(0.6) X0 X1 X2\nM 0 1 2\nDETECTOR rec[-1]\nDETECTOR rec[-2]\n"])
def test_analyze_errors_reads_a_flip_above_one_half_as_stim_does(tmp_path, capsys, text):
    # from_stim keeps such a flip as a one-entry Pauli table, which `detect` samples with Stim's rate,
    # but analyze_errors exits 4 and asks for approximate_disjoint_errors=True, which the command line
    # cannot pass. Stim writes error(0.7) D0 for the first circuit.
    stim = pytest.importorskip("stim")
    path = tmp_path / "c.stim"
    path.write_text(text)
    out = tmp_path / "c.dem"
    code, err = _run(capsys, ["analyze_errors", "--in", str(path), "--out", str(out)])
    assert code == 0, err
    assert stim.DetectorErrorModel(out.read_text()).approx_equals(stim.Circuit(text).detector_error_model(),
                                                                   atol=1e-9)


# --- option errors of analyze_errors and detect --------------------------------------------------

def _q3_magic_file():
    from sdim.examples import example_path

    return example_path("magic_state_verification")


def test_extended_qudit_spelling_keeps_the_exact_file(tmp_path):
    args = ["analyze_errors", "--in", _q3_magic_file(), "--out", str(tmp_path / "model")]
    files = []
    for fmt in ("qxdem", "xdem", "xDem", "XDEM"):
        assert main([*args, "--format", fmt]) == 0
        files.append((tmp_path / "model").read_bytes())
    assert files[0] and len(set(files)) == 1


@pytest.mark.parametrize("fmt", ("xdem", "qxdem"))
@pytest.mark.parametrize("q", (2, 3, 6, 2**31 - 2))
def test_explicit_default_cutoff_keeps_the_extended_file(tmp_path, capsys, fmt, q):
    out, path = tmp_path / "kept", tmp_path / "c.stim"
    path.write_text("X_ERROR(0.25) 0\nM 0\nDETECTOR rec[-1]\n")
    args = ["analyze_errors", "--in", str(path), "--dimension", str(q), "--out", str(out), "--format", fmt]
    assert main(args) == 0
    expected = out.read_bytes()
    out.write_bytes(b"saved")
    assert main([*args, "--clifford-cutoff", "2"]) == 0 and out.read_bytes() == expected
    for value in ("1", "3", "inf"):
        code, err = _run(capsys, [*args, "--clifford-cutoff", value])
        assert code == 1 and "--clifford-cutoff" in err
        assert out.read_bytes() == expected


def test_analyze_errors_offers_two_formats(capsys):
    with pytest.raises(SystemExit) as help_exit:
        main(["analyze_errors", "--help"])
    assert help_exit.value.code == 0
    help_text = capsys.readouterr().out
    assert "{dem,xdem}" in help_text and "qxdem" not in help_text
    with pytest.raises(SystemExit) as bad_format:
        main(["analyze_errors", "--in", _q3_magic_file(), "--format", "x"])
    assert bad_format.value.code == 1
    error = capsys.readouterr().err
    assert "choose dem or xdem" in error and "qxdem" not in error


@pytest.mark.parametrize("extra", [["--erasure"], ["--clifford-cutoff", "3"]])
def test_xdem_options_are_usage_errors(tmp_path, capsys, extra):
    from sdim.circuit_io import write_circuit
    from sdim.examples import load_example

    write_circuit(load_example("magic_state_verification", dimension=2), "m.chp", directory=str(tmp_path))
    code, err = _run(capsys, ["analyze_errors", "--in", str(tmp_path / "m.chp"), "--format", "xdem", *extra])
    assert code == 1, err


def test_a_bit_format_at_odd_q_leaves_no_output_file(tmp_path, capsys):
    # The format is checked after the file is opened, so the refusal leaves an empty file behind
    # (and samples every shot first).
    out = tmp_path / "shots.01"
    code, _ = _run(capsys, ["detect", "--in", _q3_magic_file(), "--shots", "2", "--out_format", "01",
                            "--out", str(out)])
    assert code == 1
    assert not out.exists()


# --- load_example at a dimension that is not prime -----------------------------------------------

@pytest.mark.parametrize("name", ["magic_state_verification_clifford", "encoded_magic_state_clifford",
                                  "surface_memory_t_layer_clifford"])
def test_load_example_refuses_a_dimension_that_is_not_prime(name):
    # The docstring says ValueError "if the dimension is not a prime". The magic forms are refused at
    # q = 4 by their T gates, but the Clifford twins load as circuits of dimension 4.
    from sdim.examples import load_example

    with pytest.raises(ValueError, match="prime"):
        load_example(name, dimension=4)


# --- malformed files end with one line and an exit code -------------------------------------------

@pytest.mark.parametrize("suffix, text, code", [
    (".stim", "OBSERVABLE_INCLUDE(inf)", 2), (".stim", "OBSERVABLE_INCLUDE(nan)", 2), (".stim", "H 99999999999", 2),
    (".stim", "H \u00b2", 2), (".stim", "M 0\nCX rec[-1] 0 1 1", 2), (".stim", "CCZ 0 0 1", 2),
    (".stim", "M 0\nDECISION(inf) rec[-1]", 2), (".stim", "TPP X" + "9" * 5000, 2),
    (".chp", "d", 2), (".chp", "d x", 2), (".chp", "SWAP 0 1 2", 2), (".chp", "M 0 \"", 2),
    (".chp", "TPP X" + "9" * 5000, 2), (".chp", "M 0\nDETECTOR expr=\"rec\"", 2),
    (".chp", "M 0\nDETECTOR expr=\"rec[0]/0\"", 4), (".chp", "M 0\nDETECTOR expr=\"rec[0] + [1][3]\"", 4)])
@pytest.mark.parametrize("verb", [["detect", "--shots", "1"], ["analyze_errors"]])
def test_cli_reports_malformed_files_without_a_traceback(tmp_path, capsys, suffix, text, code, verb):
    path = tmp_path / f"c{suffix}"
    path.write_text(text if suffix == ".stim" else f"c\n#\n{text}\n", encoding="utf-8")
    got, err = _run(capsys, [*verb, "--in", str(path)])
    assert got == code and len(err.strip().splitlines()) == 1
    if code == 2:
        assert f"line {1 + text.count(chr(10))}: " in err if suffix == ".stim" else "c.chp: " in err
    else:
        assert "detector D0 cannot be evaluated" in err


def test_cli_refuses_a_file_that_is_not_text(tmp_path, capsys):
    path = tmp_path / "c.chp"
    path.write_bytes(b"\xff#")
    code, err = _run(capsys, ["detect", "--in", str(path), "--shots", "1"])
    assert code == 1 and err.startswith("cannot read")


@pytest.mark.parametrize("seed", ["-1", "x", "1.5"])
def test_cli_refuses_a_bad_seed_as_a_usage_error(tmp_path, capsys, seed):
    # -1 exited with 4, the code of a circuit with no detector error model.
    path = tmp_path / "c.stim"
    path.write_text("M 0\nDETECTOR rec[-1]\n")
    with pytest.raises(SystemExit) as info:
        main(["detect", "--in", str(path), "--shots", "1", "--seed", seed])
    assert info.value.code == 1 and "--seed" in capsys.readouterr().err


@pytest.mark.parametrize("detail", ["shot rows", "chained", "", None])
def test_cli_releases_the_rows_before_reporting_a_memory_error(monkeypatch, capsys, detail):
    import weakref
    from sdim import __main__ as cli

    class Rows:
        pass

    class OutOfMemory(MemoryError):
        def __str__(self):
            # The detail fits only after the failed call releases its rows, or never for None.
            if self.rows() is not None or detail is None:
                raise MemoryError
            return detail

    def detect(args):
        rows = Rows()
        error = OutOfMemory()
        error.rows = weakref.ref(rows)
        if detail == "chained":
            try:
                raise MemoryError
            except MemoryError as cause:
                raise error from cause
        raise error

    monkeypatch.setattr(cli, "_detect", detect)
    code, err = _run(capsys, ["detect", "--in", "unused", "--shots", "1"])
    assert code == 1
    assert err == "not enough memory for this circuit and these options" + (f": {detail}" if detail else "") + "\n"


# Runs the command after argv[1] with room for that many more bytes than the process has once it has sampled a small circuit.
_LIMITED = """
import resource, sys
from sdim.__main__ import main
room, small, *command = sys.argv[1:]
main([command[0], "--in", small, "--shots", "1025", "--out", small + ".out"])
size = int(open("/proc/self/statm").read().split()[0]) * resource.getpagesize()
resource.setrlimit(resource.RLIMIT_AS, (size + int(room),) * 2)
sys.exit(main(command))
"""


def _limited(tmp_path, room, *command, **options):
    small = tmp_path / "small.stim"
    small.write_text("X_ERROR(0.1) 0\nM 0\nDETECTOR rec[-1]\n")
    return subprocess.Popen([sys.executable, "-c", _LIMITED, str(room), str(small), *command], stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE, **options)


@pytest.mark.skipif(sys.platform != "linux", reason="sets a limit on the memory of a process")
@pytest.mark.parametrize("verb", ["sample", "detect"])
def test_cli_reports_a_batch_that_does_not_fit_in_memory(verb, tmp_path):
    # The files are written in pieces of at least 1024 shots, here of 300 MB.
    path, count = tmp_path / "c.stim", 300000
    path.write_text("M " + " ".join(map(str, range(count))) + "\n"
                    + "".join(f"DETECTOR rec[-{k}]\n" for k in range(1, count + 1)))
    process = _limited(tmp_path, 1 << 27, verb, "--in", str(path), "--shots", "1024", "--out", str(tmp_path / "out"))
    try:
        _, err = process.communicate(timeout=120)
    finally:
        process.kill()
    assert process.returncode == 1 and b"not enough memory" in err, err[-2000:]


@pytest.mark.skipif(sys.platform != "linux", reason="sets a limit on the memory of a process")
@pytest.mark.parametrize("verb", ["sample", "detect"])
def test_cli_writes_until_the_reader_has_enough(verb, tmp_path):
    # As in `python -m sdim detect --shots 1000000000000 | head`. After 100 MB the reader closes, and the process never had
    # more than its 512 MB.
    path = tmp_path / "c.stim"
    path.write_text("M 0\nDETECTOR rec[-1]\n" + "".join(f"OBSERVABLE_INCLUDE({k}) rec[-1]\n" for k in range(20)))
    process = _limited(tmp_path, 1 << 29, verb, "--in", str(path), "--shots", str(2 ** 60))
    try:
        for _ in range(100):
            assert process.stdout.read(10 ** 6) == b"0\n" * 500000
        process.stdout.close()
        assert process.wait(timeout=60) == 0
        assert b"Traceback" not in process.stderr.read()
    finally:
        process.kill()
        process.wait()
        process.stderr.close()


# --- files that would run until memory ends ---------------------------------------------------------

@pytest.mark.parametrize("text", [
    "REPEAT 1000000000000 {\nH 0\n}", "REPEAT 1000000000000 {\n}", "REPEAT 10001 {\nREPEAT 10001 {\nH 0\n}\n}",
    "REPEAT " + "9" * 5000 + " {\nH 0\n}"])
def test_from_stim_refuses_repeat_blocks_that_never_end(text):
    with pytest.raises(ValueError, match="line 1: the REPEAT blocks unroll to more than 100000000 instructions"):
        from_stim(text)


def test_from_stim_limits_can_be_raised(monkeypatch):
    from sdim import stim_io

    text = "REPEAT 3 {\nREPEAT 4 {\nM 0\n}\nH 0\n}\nX 0\nOBSERVABLE_INCLUDE(9) rec[-1]\n"
    monkeypatch.setattr(stim_io, "MAX_INSTRUCTIONS", 15)
    monkeypatch.setattr(stim_io, "MAX_OBSERVABLES", 10)
    circuit = from_stim(text)
    assert [op.name for op in circuit.operations].count("M") == 12
    assert [op.name for op in circuit.operations].count("LOGICAL_OBSERVABLE") == 10
    monkeypatch.setattr(stim_io, "MAX_INSTRUCTIONS", 14)
    with pytest.raises(ValueError, match="line 1: .*MAX_INSTRUCTIONS"):
        from_stim(text)
    monkeypatch.setattr(stim_io, "MAX_INSTRUCTIONS", 15)
    monkeypatch.setattr(stim_io, "MAX_OBSERVABLES", 9)
    with pytest.raises(ValueError, match="line 8: the observable index 9 .*MAX_OBSERVABLES"):
        from_stim(text)


def test_from_stim_refuses_what_is_out_of_range():
    for index in ("5000000", "1e30"):
        with pytest.raises(ValueError, match="line 1: the observable index"):
            from_stim(f"OBSERVABLE_INCLUDE({index})")
    from_stim("H 16777215")
    with pytest.raises(ValueError, match="line 1: the qubit index 16777216 is above 16777215"):
        from_stim("H 16777216")
    with pytest.raises(ValueError, match="nested too deep"):
        from_stim("REPEAT 1 {\n" * 5000 + "H 0\n" + "}\n" * 5000)


@pytest.mark.parametrize("header", ["", "xdem 1 detectors 1 observables 0 gauge 0 hidden 0 tc 0\n"])
def test_xdem_refuses_repeat_blocks_that_never_end(header):
    from sdim import _magic_xdem as mx

    line = 1 + bool(header)
    for text in ("repeat 1000000000 {\nerror(0.1) D0\n}\n", "repeat 1000000000 {\n}\n",
                 "repeat 10001 {\nrepeat 10001 {\nerror(0.1) D0\n}\n}\n"):
        with pytest.raises(mx.XdemError, match=f"line {line}: the repeat blocks unroll to more than 100000000 lines"):
            mx.read_xdem(header + text)
    assert len(mx.read_xdem(header + "repeat 3 {\nrepeat 2 {\nerror(0.1) D0\n}\n}\n").lines) == 6
