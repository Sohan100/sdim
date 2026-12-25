"""Refusals and corner cases of the shot file commands, the .dem reader and analyze_errors --keep_tags."""
import gc
import io
import os

import numpy as np
import pytest

from sdim import _streams
from sdim.__main__ import main
from sdim._dem_files import read_model
from sdim._shots import read_shots
from sdim.dem import DetectorErrorModel, ErrorMechanism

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
    assert main(["sample_dem", "--in", model, "--out", os.devnull, "--obs_out", os.devnull]) == 0
    assert main(["convert", "--num_measurements", "1", "--in", os.devnull, "--out", os.devnull]) == 0


@pytest.mark.parametrize("fmt", ["b8", "ptb64"])
def test_empty_files_of_no_columns(fmt, tmp_path):
    circuit = _write(tmp_path, "c.stim", CIRCUIT)
    records, empty, full = (_write(tmp_path, n, t) for n, t in (("m", "1\n" * 64), ("e", b""), ("f", b"x")))
    argv = ["m2d", "--circuit", circuit, "--in", records, "--out", str(tmp_path / "d"), "--sweep_format", fmt]
    assert main(argv + ["--sweep", empty]) == 0 and (tmp_path / "d").read_bytes() == b"1\n" * 64
    assert main(argv + ["--sweep", full]) != 0
    # As Stim: errors of no columns cannot be replayed from a file that holds no bytes.
    model = _write(tmp_path, "d.dem", "detector D0\n")
    argv = ["sample_dem", "--in", model, "--shots", "64", "--out", str(tmp_path / "s"), "--replay_err_in_format", fmt]
    assert main(argv + ["--replay_err_in", empty]) != 0


def test_the_column_of_an_error_that_flips_nothing_holds_whether_it_happened(tmp_path):
    model = _write(tmp_path, "d.dem", "error(0.75)\nerror(1) D0\nerror(1)\nerror(0)\nerror(0.25)\nerror(0.5) D0\n")
    argv = ["sample_dem", "--in", model, "--shots", "100000", "--seed", "3", "--out", str(tmp_path / "o")]
    assert main(argv + ["--err_out", str(tmp_path / "e")]) == 0
    record = read_shots(tmp_path / "e", "01", num_measurements=6)
    np.testing.assert_allclose(record.mean(axis=0), [0.75, 1, 1, 0, 0.25, 0.5], atol=0.006)
    detectors = (tmp_path / "o").read_bytes()
    assert main(argv) == 0 and (tmp_path / "o").read_bytes() == detectors          # the stream is the same
    assert main(argv + ["--err_out", str(tmp_path / "e2")]) == 0
    assert (tmp_path / "e2").read_bytes() == (tmp_path / "e").read_bytes()


@pytest.mark.parametrize("events", [False, True])
def test_errors_that_flip_nothing_follow_the_seed(events, monkeypatch):
    """They were drawn without the seed after a call with a given number of faults."""
    monkeypatch.setattr(_streams, "EVENTS", events)
    model = DetectorErrorModel(3, 1, 0, [ErrorMechanism(0.4, [{0: 1}]), ErrorMechanism(0.5, [{}])], [""], [])
    files = []
    for counted in (False, False, True, True):
        sampler, out = model.compile_sampler(seed=4), io.BytesIO()
        if counted:
            sampler.sample_with_fault_count(1, 3)
        sampler.sample_write(200, err_out_file=out)
        files.append(out.getvalue())
    assert len(set(files)) == 1


@pytest.mark.parametrize("q", [3, 5, 257])
def test_errors_that_flip_nothing_at_other_dimensions(q):
    model = DetectorErrorModel(q, 1, 0, [ErrorMechanism(0.4, [{}, {}]), ErrorMechanism(1.0, [{0: 1}])], [""], [])
    sampler = model.compile_sampler(seed=5, dtype="auto")
    seen = []
    for _ in range(2):                                   # the stream goes on from call to call
        out = io.BytesIO()
        sampler.sample_write(40000, err_out_file=out)
        seen.append(read_shots(io.BytesIO(out.getvalue()), "01", num_measurements=3, dimension=q))
    assert not np.array_equal(*seen)
    np.testing.assert_allclose((seen[0][:, :2] != 0).mean(axis=0), 0.4 * (q - 1) / q, atol=0.01)
    del model
    gc.collect()
    fresh = DetectorErrorModel(q, 1, 0, [ErrorMechanism(0.4, [{}])], [""], []).compile_sampler(seed=5)
    gc.collect()
    with pytest.raises(ValueError, match="Keep the model alive"):
        fresh.sample_write(1, err_out_file=io.BytesIO())


def _old_options():
    """The long options of the commands of 2.0.2, from its argparse calls."""
    common = ["--help", "--in", "--stim", "--dimension", "--out"]
    return {"detect": common + ["--shots", "--seed", "--out_format", "--obs_out"],
            "analyze_errors": common + ["--clifford-cutoff", "--erasure", "--format"]}


_VALUES = {"--in": "x.stim", "--stim": None, "--dimension": "3", "--out": "y", "--shots": "7", "--seed": "9",
           "--out_format": "b8", "--obs_out": "z", "--clifford-cutoff": "3", "--erasure": None, "--format": "xdem"}
_DESTS = {"--in": "in_file", "--clifford-cutoff": "clifford_cutoff"}


@pytest.mark.parametrize("verb", ["detect", "analyze_errors"])
def test_every_short_form_of_2_0_2_keeps_its_meaning(verb, monkeypatch, capsys):
    from sdim import __main__ as cli

    got = {}
    monkeypatch.setattr(cli, f"_{verb.split('_')[0]}", lambda args: got.update(vars(args)))
    options = _old_options()[verb]
    base = [verb, "--in", "c.stim"] + (["--shots", "1"] if verb == "detect" else [])
    checked = 0
    for option in options[1:]:
        for short in (option[:n] for n in range(3, len(option) + 1)):
            meant = [o for o in options if o.startswith(short)]
            if short not in options and len(meant) != 1:
                continue                             # ambiguous in 2.0.2
            name = short if short in options else meant[0]
            value = _VALUES[name]
            got.clear()
            assert cli.main(base + [short] + ([] if value is None else [value])) == 0, (short, capsys.readouterr().err)
            dest = _DESTS.get(name, name[2:])
            assert got[dest] in (True, value, int(value) if value and value.isdigit() else value), short
            checked += 1
    assert checked > 20


@pytest.mark.parametrize("text", [
    "error() D0", "error D0", "repeat 2 {}", "repeat 2 {\n}", "repeat 0 {\nerror(0.1) D0\n}", "error(0.1) D0 ^",
    "error(0.1) ^ D0", "error(0.1) D0 ^ ^ D1", "error(0.1) D0 ^ D1", "error(0.1,) D0", "error(0.1, 0.2) D0",
    "error(1.5) D0", "error(0.1)", "detector D0 D1", "detector", "detector()D0", "detector(1, 2) D0", "detector D0 ^",
    "detector L0", "logical_observable(1) L0", "logical_observable() L0", "logical_observable L0 L1",
    "logical_observable D0", "shift_detectors 1", "shift_detectors(1, 2) 0", "shift_detectors", "shift_detectors D0",
    "error(0.1) D0 D0", "error(0.1) d0", "ERROR(0.1) D0", "error[a](0.1) D0", "error[a\\x](0.1) D0", "error(0.1) X0",
    "}", "repeat 2 {", "repeat {\n}", "detector[t] D0",
    "repeat 2 { error(0.1) D0 }", "repeat 2 {error(0.1) D0\n}", "repeat 2 {\nerror(0.1) D0\n} error(0.2) D1",
    "repeat 2{\n}", "repeat 2 {} error(0.1) D0", "error(0.1) D0 {", "} error(0.1) D0", "error (0.1) D0",
    "detector [a] D0", "detector (1) D0", "repeat[t] 2 {\n}",
    "repeat 0 {\nerror(0.1) L1 D5\n}", "repeat 0 {\nlogical_observable L3\ndetector D9\n}",
])
def test_the_reader_takes_what_stim_takes(text):
    stim = pytest.importorskip("stim")

    def takes(read):
        try:
            read(text)
        except (ValueError, IndexError):          # stim raises IndexError for unbalanced braces
            return False
        return True

    assert takes(read_model) == takes(stim.DetectorErrorModel)
    if takes(read_model):
        theirs, mine = stim.DetectorErrorModel(text), read_model(text).model
        assert (mine.num_detectors, mine.num_observables) == (theirs.num_detectors, theirs.num_observables)
        assert len(mine.mechanisms) == theirs.num_errors


def test_a_space_between_a_tag_and_the_numbers_is_accepted():
    """Stim refuses it. The reader keeps taking it."""
    model = read_model("error[a] (0.1) D0\n")
    assert model.tags == ["a"] and model.model.mechanisms[0].probability == 0.2


def test_one_line_for_a_wrong_input(tmp_path, capsys):
    model = _write(tmp_path, "d.dem", "repeat 2 {\n" * 1500 + "error(0.1) D0\n" + "}\n" * 1500)
    assert main(["sample_dem", "--in", model, "--out", str(tmp_path / "o")]) in (1, 2)
    assert len(capsys.readouterr().err.splitlines()) == 1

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



@pytest.mark.parametrize("line", ["ERROR(0.1) D0=1", "ERROR( 0.1 ) D0=1", "ERROR(0.1)D0=1"])
def test_the_spacings_that_2_0_2_reads(line):
    """2.0.2 reads sdim's own text only, and these spellings of its ERROR line."""
    model = read_model(f"DIMENSION 2\nDETECTORS 1\nOBSERVABLES 0\n{line}\n").model
    assert [(m.probability, m.generators) for m in model.mechanisms] == [(0.1, [{0: 1}])]
