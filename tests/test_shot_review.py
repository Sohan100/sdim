"""Refusals and corner cases of the shot file commands, the .dem reader and analyze_errors --keep_tags."""
import numpy as np
import pytest

from sdim.__main__ import main
from sdim._dem_files import read_model
from sdim._shots import read_shots

CIRCUIT = "R 0\nX_ERROR(0.1) 0\nM 0\nDETECTOR rec[-1]\nOBSERVABLE_INCLUDE(0) rec[-1]\n"
SPLIT = """R 0
RX 1
CX 1 0
PAULI_CHANNEL_1[a](0.1,0.05,0.02) 0
MXX 0 1
MZZ 0 1
DETECTOR[d] rec[-1]
DETECTOR rec[-2]
"""


def _write(folder, name, text):
    path = folder / name
    path.write_bytes(text if isinstance(text, bytes) else text.encode())
    return str(path)


@pytest.mark.parametrize("option", ["--ob", "--obs", "--obs_", "--obs_o", "--obs_ou", "--obs_out"])
def test_detect_keeps_the_short_forms_of_obs_out(option, tmp_path):
    circuit = _write(tmp_path, "c.stim", CIRCUIT)
    for extra in ([option, str(tmp_path / "o")], [f"{option}={tmp_path / 'o'}"]):
        assert main(["detect", "--in", circuit, "--shots", "3", "--out", str(tmp_path / "d"), *extra]) == 0
        assert len((tmp_path / "o").read_bytes().split()) == 3


@pytest.mark.parametrize("text", [
    "repeat 1000000000 {\nrepeat 1000000000 {\n}\n}\nerror(0.1) D0\n",
    "repeat 1000000000 {\nrepeat 1000000000 {}\n}\nerror(0.1) D0\n",
    "repeat 2 {}\nerror(0.1) D0\n",
    "repeat 1 {\n" * 1500 + "error(0.1) D0\n" + "}\n" * 1500,
])
def test_blocks_cost_what_they_write(text):
    assert read_model(text).model.num_detectors == 1


@pytest.mark.parametrize("text", [
    "repeat 1000000000 {\nerror(0.1) D0\n}\n",
    "repeat 100000 {\nrepeat 100000 {\nshift_detectors 1\n}\n}\n",
    "repeat 2 {\n" * 1500 + "error(0.1) D0\n" + "}\n" * 1500,
    "error(0.1) D1000000000000\n",
    "error(0.1) D0 ^\n", "error(0.1) ^ D0\n", "error(0.1) D0 ^ ^ D1\n", "error(0.1,) D0\n", "detector D0 D1\n",
    "logical_observable(1) L0\n", "error[\\x](0.1) D0\n", "error[a\\](0.1) D0\n",
])
def test_text_that_is_refused(text):
    with pytest.raises(ValueError, match="line"):
        read_model(text)


def test_an_error_without_a_probability_never_fires():
    assert read_model("error() D0\n").model.mechanisms[0].probability == 0


@pytest.mark.parametrize("argv, words", [
    (["m2d", "--circuit", "C", "--in", "M", "--out", "O", "--out_format", "ptb64"], "ptb64"),
    (["convert", "--num_measurements", "1", "--in", "M", "--out", "O", "--out_format", "ptb64"], "ptb64"),
    (["m2d", "--circuit", "C", "--in", "M", "--out", "M"], "input"),
    (["m2d", "--circuit", "C", "--in", "M", "--out", "O", "--obs_out", "O"], "two files"),
    (["sample_dem", "--in", "D", "--out", "O", "--obs_out", "O"], "file of its own"),
    (["sample_dem", "--in", "B", "--out", "O"], "line 1"),
])
def test_commands_give_a_message(argv, words, tmp_path, capsys):
    files = {"C": _write(tmp_path, "c.stim", CIRCUIT), "M": _write(tmp_path, "m", "1\n"),
             "D": _write(tmp_path, "d.dem", "error(0.1) D0\n"), "B": _write(tmp_path, "b.dem", "error[\\x](0.1) D0\n"),
             "O": str(tmp_path / "o")}
    assert main([files.get(a, a) for a in argv]) != 0
    assert words in capsys.readouterr().err
    assert (tmp_path / "m").read_bytes() == b"1\n"


def test_dev_null_may_be_used_twice(tmp_path):
    model = _write(tmp_path, "d.dem", "error(0.1) D0 L0\n")
    assert main(["sample_dem", "--in", model, "--out", "/dev/null", "--obs_out", "/dev/null"]) == 0
    assert main(["convert", "--num_measurements", "1", "--in", "/dev/null", "--out", "/dev/null"]) == 0


@pytest.mark.parametrize("fmt", ["b8", "ptb64"])
def test_empty_files_of_no_columns(fmt, tmp_path):
    circuit = _write(tmp_path, "c.stim", CIRCUIT)
    records, empty, full = (_write(tmp_path, n, t) for n, t in (("m", "1\n" * 64), ("e", b""), ("f", b"x")))
    argv = ["m2d", "--circuit", circuit, "--in", records, "--out", str(tmp_path / "d"), "--sweep_format", fmt]
    assert main(argv + ["--sweep", empty]) == 0 and (tmp_path / "d").read_bytes() == b"1\n" * 64
    assert main(argv + ["--sweep", full]) != 0
    model = _write(tmp_path, "d.dem", "detector D0\n")
    argv = ["sample_dem", "--in", model, "--shots", "64", "--out", str(tmp_path / "s"), "--replay_err_in_format", fmt]
    assert main(argv + ["--replay_err_in", empty]) == 0 and (tmp_path / "s").read_bytes() == b"0\n" * 64
    assert main(argv + ["--replay_err_in", full]) != 0


def test_the_column_of_an_error_that_flips_nothing_stays_0(tmp_path):
    model = _write(tmp_path, "d.dem", "error(0.75)\nerror(1) D0\nerror(1)\n")
    assert main(["sample_dem", "--in", model, "--shots", "20", "--out", str(tmp_path / "o"), "--err_out",
                 str(tmp_path / "e")]) == 0
    assert np.array_equal(read_shots(tmp_path / "e", "01", num_measurements=3), [[0, 1, 0]] * 20)


def _errors(dem):
    return {(e.tag, tuple(str(t) for t in e.targets_copy())): e.args_copy()[0]
            for e in dem.flattened() if e.type == "error"}


def test_keep_tags_splits_a_pauli_channel_as_without_it(tmp_path):
    circuit, out = _write(tmp_path, "c.stim", SPLIT), tmp_path / "m.dem"
    assert main(["analyze_errors", "--in", circuit, "--out", str(out)]) == 0
    plain = out.read_text()
    assert main(["analyze_errors", "--in", circuit, "--keep_tags", "--out", str(out)]) == 0
    tagged = out.read_text()
    assert tagged == plain.replace("error(", "error[a](") + "detector[d] D0\n"
    untagged = _write(tmp_path, "u.stim", SPLIT.replace("[a]", "").replace("[d]", ""))
    assert main(["analyze_errors", "--in", untagged, "--keep_tags", "--out", str(out)]) == 0
    assert out.read_text() == plain
    stim = pytest.importorskip("stim")
    theirs = stim.Circuit(SPLIT).detector_error_model(approximate_disjoint_errors=True)
    assert _errors(stim.DetectorErrorModel(tagged)) == pytest.approx(_errors(theirs), rel=1e-9)

