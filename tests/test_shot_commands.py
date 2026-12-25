"""
python -m sdim sample, m2d, convert, sample_dem and detect's added options, and CompiledDemSampler.sample_write:
against Stim at q = 2, and against the arrays at q = 3, 5 and 257.
"""
import io
import subprocess
import sys

import numpy as np
import pytest

import sdim.gatedata as gatedata
from sdim import Circuit
from sdim.__main__ import main
from sdim._dem_files import read_model
from sdim._shots import FORMATS, ShotFileError, read_shots, write_shots
from sdim.dem import DetectorErrorModel, ErrorMechanism
from sdim.stim_io import from_stim

@pytest.fixture(autouse=True)
def switches_on(monkeypatch):
    """Sweep values and tags are off in the library. These tests turn them on."""
    monkeypatch.setattr(gatedata, "_SWEEP_VALUES", True)
    monkeypatch.setattr(gatedata, "_TAGS", True)


CIRCUIT = """
R 0 1 2
X 0
CX sweep[0] 0
CY sweep[2] 1
CX 0 2
X_ERROR(0.2) 0 1 2
M 0 1 2
CX rec[-3] 1
M 1
DETECTOR rec[-4] rec[-2]
DETECTOR rec[-3]
DETECTOR rec[-2]
DETECTOR rec[-1] rec[-3] rec[-4]
OBSERVABLE_INCLUDE(1) rec[-3]
"""
DEM = """
error[a](0.1) D0 D1
error(0) D2
error(1) D1 L1 ^ D0
error(0.75) D3 D3 D2
error(0.3)
repeat 2 {
    error(0.25) D0 ^ D1 L0
    shift_detectors 2
}
detector[t](1, 2) D1
logical_observable L2
"""
STIM_FORMATS = ("01", "b8", "r8", "hits", "dets")


def _stim_main(stim, *args):
    assert stim.main(command_line_args=[str(a) for a in args]) == 0


def _run(*args):
    code = main([str(a) for a in args])
    assert code == 0, args
    return code


@pytest.fixture
def folder(tmp_path):
    (tmp_path / "c.stim").write_text(CIRCUIT)
    (tmp_path / "d.dem").write_text(DEM)
    rng = np.random.default_rng(0)
    write_shots(tmp_path / "m.01", rng.integers(0, 2, (128, 4)), "01", num_measurements=4)
    write_shots(tmp_path / "s.01", rng.integers(0, 2, (128, 3)), "01", num_measurements=3)
    return tmp_path


@pytest.mark.parametrize("fmt", STIM_FORMATS)
@pytest.mark.parametrize("flags", [(), ("--append_observables",), ("--ran_without_feedback",),
                                   ("--skip_reference_sample",)])
def test_m2d_equals_stim(folder, fmt, flags):
    stim = pytest.importorskip("stim")
    files = {}
    for tool, run in (("stim", lambda *a: _stim_main(stim, *a)), ("sdim", _run)):
        run("m2d", "--circuit", folder / "c.stim", "--in", folder / "m.01", "--in_format", "01", "--sweep",
            folder / "s.01", "--sweep_format", "01", "--out", folder / f"{tool}.d", "--out_format", fmt, "--obs_out",
            folder / f"{tool}.o", "--obs_out_format", fmt, *flags)
        files[tool] = (folder / f"{tool}.d").read_bytes(), (folder / f"{tool}.o").read_bytes()
    assert files["sdim"] == files["stim"]


@pytest.mark.parametrize("fmt", STIM_FORMATS)
@pytest.mark.parametrize("types", ["M", "DL", "MDL"])
@pytest.mark.parametrize("split", [False, True])
def test_convert_equals_stim(folder, fmt, types, split):
    stim = pytest.importorskip("stim")
    counts = {"num_measurements": 4 * ("M" in types), "num_detectors": 4 * ("D" in types),
              "num_observables": 2 * ("L" in types)}
    data = np.random.default_rng(1).integers(0, 2, (64, sum(counts.values())))
    write_shots(folder / "in", data, fmt, **counts)
    files = {}
    for tool, run in (("stim", lambda *a: _stim_main(stim, *a)), ("sdim", _run)):
        extra = ["--obs_out", folder / f"{tool}.o", "--obs_out_format", "dets"] if split else []
        run("convert", "--in", folder / "in", "--in_format", fmt, "--out", folder / f"{tool}.d", "--out_format",
            "dets", "--circuit", folder / "c.stim", "--types", types, *extra)
        files[tool] = [(folder / f"{tool}.d").read_bytes()] + ([(folder / f"{tool}.o").read_bytes()] if split else [])
    assert files["sdim"] == files["stim"]


@pytest.mark.parametrize("source", [("--dem", "d.dem"), ("--num_detectors", "3", "--num_observables", "2"),
                                    ("--bits_per_shot", "5")])
def test_convert_sizes_equal_stims(folder, source):
    stim = pytest.importorskip("stim")
    if source[0] == "--dem":
        source = ("--dem", folder / "d.dem")
        model = stim.DetectorErrorModel(DEM)
        columns = model.num_detectors + model.num_observables
    else:
        columns = 5
    write_shots(folder / "in", np.random.default_rng(2).integers(0, 2, (64, columns)), "01", num_measurements=columns)
    out = "hits" if source[0] == "--bits_per_shot" else "dets"
    for tool, run in (("stim", lambda *a: _stim_main(stim, *a)), ("sdim", _run)):
        run("convert", "--in", folder / "in", "--in_format", "01", "--out", folder / tool, "--out_format", out, *source)
    assert (folder / "sdim").read_bytes() == (folder / "stim").read_bytes()


def test_the_model_reader_counts_as_stim():
    stim = pytest.importorskip("stim")
    theirs = stim.DetectorErrorModel(DEM)
    read = read_model(DEM)
    assert (read.model.num_detectors, read.model.num_observables, len(read.model.mechanisms)) == (
        theirs.num_detectors, theirs.num_observables, theirs.num_errors)
    assert read.tags[0] == "a" and list(read.detector_tags.values()) == ["t"]


@pytest.mark.parametrize("fmt", STIM_FORMATS)
def test_replayed_errors_equal_stims(folder, fmt):
    stim = pytest.importorskip("stim")
    errors = stim.DetectorErrorModel(DEM).num_errors
    write_shots(folder / "e", np.random.default_rng(3).integers(0, 2, (64, errors)), fmt, num_measurements=errors)
    files = {}
    for tool, run in (("stim", lambda *a: _stim_main(stim, *a)), ("sdim", _run)):
        run("sample_dem", "--in", folder / "d.dem", "--shots", 64, "--replay_err_in", folder / "e",
            "--replay_err_in_format", fmt, "--out", folder / f"{tool}.d", "--out_format", fmt, "--obs_out",
            folder / f"{tool}.o", "--obs_out_format", fmt, "--err_out", folder / f"{tool}.e", "--err_out_format", fmt)
        files[tool] = [(folder / f"{tool}.{k}").read_bytes() for k in "doe"]
    assert files["sdim"] == files["stim"]


def test_sampled_errors_follow_the_model(folder):
    stim = pytest.importorskip("stim")
    shots = 200_000
    _run("sample_dem", "--in", folder / "d.dem", "--shots", shots, "--seed", 5, "--out", folder / "d", "--err_out",
         folder / "e", "--obs_out", folder / "o")
    errors = stim.DetectorErrorModel(DEM).num_errors
    record = read_shots(folder / "e", "01", num_measurements=errors)
    expected = np.array([i.args_copy()[0] for i in stim.DetectorErrorModel(DEM).flattened() if i.type == "error"])
    np.testing.assert_allclose(record.mean(axis=0), expected, atol=0.006)
    # The detectors and observables are those of the errors written.
    _run("sample_dem", "--in", folder / "d.dem", "--shots", shots, "--replay_err_in", folder / "e", "--out",
         folder / "d2", "--obs_out", folder / "o2")
    assert (folder / "d").read_bytes() == (folder / "d2").read_bytes()
    assert (folder / "o").read_bytes() == (folder / "o2").read_bytes()


def _qudit_model(q):
    circuit = Circuit(3, q)
    circuit.add_gate("RESET", [0, 1, 2])
    circuit.add_gate("N1", [0, 1, 2], prob=0.3)
    circuit.add_gate("N2", 0, 1, prob=0.2)
    circuit.add_gate("N1", 2, pauli_probs={(1, 0): 0.1, (1, 1): 0.05})
    circuit.add_gate("CNOT", 0, 1)
    circuit.add_gate("CNOT", 1, 2)
    circuit.add_gate("M", [0, 1, 2])
    for k in (1, 2, 3):
        circuit.add_gate("DETECTOR", expr=f"rec[-{k}]")
    circuit.add_gate("LOGICAL_OBSERVABLE", expr="rec[-1] + rec[-2]")
    return DetectorErrorModel.from_circuit(circuit)


@pytest.mark.parametrize("q", [3, 5, 257])
@pytest.mark.parametrize("fmt", FORMATS)
def test_sample_write_against_the_arrays(tmp_path, q, fmt):
    model = _qudit_model(q)
    assert any(m.table is not None for m in model.mechanisms)
    shots = 640
    files = {k: tmp_path / k for k in ("d", "o", "e", "d2", "o2")}
    model.compile_sampler(seed=7).sample_write(shots, det_out_file=files["d"], det_out_format=fmt,
                                               obs_out_file=files["o"], obs_out_format=fmt, err_out_file=files["e"],
                                               err_out_format=fmt)
    det, obs, fired = model.compile_sampler(seed=7).sample(shots, return_fired=True)
    np.testing.assert_array_equal(read_shots(files["d"], fmt, num_detectors=3, dimension=q), det)
    np.testing.assert_array_equal(read_shots(files["o"], fmt, num_observables=1, dimension=q), obs)
    width = sum(len(m.generators) for m in model.mechanisms)
    errors = read_shots(files["e"], fmt, num_measurements=width, dimension=q).astype(np.int64)
    # The slow sum, one mechanism at a time.
    total = np.zeros((shots, 4), dtype=np.int64)
    column = 0
    for m in model.mechanisms:
        for g in m.generators:
            for t, v in g.items():
                total[:, t] = (total[:, t] + errors[:, column] * v) % q
            column += 1
    np.testing.assert_array_equal(total, np.concatenate((det, obs), axis=1))
    again = model.compile_sampler(seed=0)
    again.sample_write(shots, det_out_file=files["d2"], det_out_format=fmt, obs_out_file=files["o2"],
                       obs_out_format=fmt, replay_err_in_file=files["e"], replay_err_in_format=fmt)
    assert files["d2"].read_bytes() == files["d"].read_bytes()
    assert files["o2"].read_bytes() == files["o"].read_bytes()


def test_sample_write_goes_in_blocks(tmp_path, monkeypatch):
    from sdim import _dem_files

    model = _qudit_model(3)
    model.compile_sampler(seed=2).sample_write(3000, det_out_file=tmp_path / "a", err_out_file=tmp_path / "ae")
    monkeypatch.setattr(_dem_files, "_CELLS", 1)
    sampler = model.compile_sampler(seed=2)
    sampler.sample_write(3000, det_out_file=tmp_path / "b", err_out_file=tmp_path / "be")
    assert (tmp_path / "a").read_bytes() == (tmp_path / "b").read_bytes()
    assert (tmp_path / "ae").read_bytes() == (tmp_path / "be").read_bytes()
    # The stream has moved on by the shots written.
    whole = model.compile_sampler(seed=2).sample(3010)[0]
    np.testing.assert_array_equal(sampler.sample(10)[0], whole[3000:])


def test_sample_write_memory(tmp_path):
    import tracemalloc

    peaks = []
    for shots in (1_000_000, 4_000_000):
        sampler = _qudit_model(3).compile_sampler(seed=2)
        tracemalloc.start()
        sampler.sample_write(shots, det_out_file=tmp_path / "d", det_out_format="b8", err_out_file=tmp_path / "e",
                             err_out_format="b8")
        peaks.append(tracemalloc.get_traced_memory()[1])
        tracemalloc.stop()
    assert peaks[1] < 1.5 * peaks[0] < 200e6


def test_sample_write_refusals(tmp_path, monkeypatch):
    model = DetectorErrorModel(2, 1, 0, [ErrorMechanism(0.5, [{0: 1}])], [""], [])
    sampler = model.compile_sampler(seed=0)
    with pytest.raises(ValueError, match="multiple of 64"):
        sampler.sample_write(10, det_out_file=tmp_path / "d", det_out_format="ptb64")
    with pytest.raises(ValueError, match="file of its own"):
        sampler.sample_write(10, det_out_file=tmp_path / "d", err_out_file=tmp_path / "d")
    with pytest.raises(ValueError, match="format must be"):
        sampler.sample_write(10, det_out_file=tmp_path / "d", det_out_format="csv")
    (tmp_path / "e").write_text("1\n0\n")
    (tmp_path / "d").write_text("old")
    with pytest.raises(ShotFileError, match="after 2 shots"):
        sampler.sample_write(3, det_out_file=tmp_path / "d", replay_err_in_file=tmp_path / "e")
    assert (tmp_path / "d").read_text() == "old"
    with pytest.raises(ShotFileError, match="line 1"):
        sampler.sample_write(1, det_out_file=tmp_path / "d", replay_err_in_file=io.BytesIO(b"2\n"))
    model.compile_sampler(seed=0, fast=True).sample_write(1, err_out_file=tmp_path / "x")
    assert (tmp_path / "x").read_text() in ("0\n", "1\n")
    with monkeypatch.context() as patch:
        patch.setattr("sdim._streams.EVENTS", False)
        with pytest.raises(ValueError, match="fast=True"):
            model.compile_sampler(seed=0, fast=True).sample_write(1, err_out_file=tmp_path / "x")
    model.mechanisms.append(ErrorMechanism(0.5, [{0: 1}]))
    out = io.BytesIO()
    sampler.sample_write(2, err_out_file=out)          # the sampler's own copy of the model: one column
    assert len(out.getvalue()) == 4


def test_replay_of_a_mechanism_that_never_fires():
    """Stim replays error(0). The sampler holds no generators for it, so this needs the model."""
    model = DetectorErrorModel(3, 2, 0, [ErrorMechanism(0.0, [{1: 2}]), ErrorMechanism(0.5, [{0: 1}])], ["", ""], [])
    sampler = model.compile_sampler(seed=0)
    out = io.BytesIO()
    sampler.sample_write(1, det_out_file=out, replay_err_in_file=io.BytesIO(b"sdim-shots 1 q=3 format=01 columns=2\n"
                                                                   b"1,1\nsdim-end rows=00000000000000000001\n"))
    assert out.getvalue().split(b"\n")[1] == b"1,2"
    del model
    import gc

    gc.collect()
    with pytest.raises(ValueError, match="probability 0"):
        sampler.sample_write(1, det_out_file=io.BytesIO(), replay_err_in_file=io.BytesIO(
            b"sdim-shots 1 q=3 format=01 columns=2\n1,0\nsdim-end rows=00000000000000000001\n"))


@pytest.mark.parametrize("text, words", [
    ("error(2) D0", "line 1"), ("error(0.1) X0", "line 1"), ("repeat 2 {\nerror(0.1) D0", "line 1"),
    ("}", "line 1"), ("detector L0", "line 1"), ("error(a) D0", "line 1"), ("nonsense", "line 1"),
    ("repeat 100000000 {\nerror(0.1) D0\n}", "instructions"),
])
def test_refused_models(text, words):
    with pytest.raises(ValueError, match=words):
        read_model(text)


@pytest.mark.parametrize("q", [2, 3, 5, 257])
def test_commands_on_pipes(tmp_path, q):
    """sample | m2d | convert, the data through stdin and stdout."""
    (tmp_path / "c.stim").write_text("R 0 1 2\nCX 0 1\nCX sweep[0] 2\nM 0 1 2\nDETECTOR rec[-1]\nDETECTOR rec[-2]\n")

    def run(data, *args):
        done = subprocess.run([sys.executable, "-m", "sdim", *map(str, args)], input=data, capture_output=True, cwd=tmp_path)
        assert done.returncode == 0, done.stderr
        return done.stdout

    circuit = ("--circuit", "c.stim", "--dimension", q)
    records = run(None, "sample", "--in", "c.stim", "--dimension", q, "--shots", 5, "--seed", 1)
    events = run(records, "m2d", *circuit, "--out_format", "b8")
    table = run(events, "convert", "--in_format", "b8", "--num_detectors", 2, "--dimension", q, "--out_format", "01")
    write_shots(tmp_path / "z", np.zeros((5, 2), int), "01", num_detectors=2, dimension=q)
    assert table == (tmp_path / "z").read_bytes()
    assert run(None, "sample", "--in", "c.stim", "--dimension", q, "--shots", 5, "--seed", 1) == records
    model = b"error(0.5) D0\n" if q == 2 else b"DIMENSION %d\nDETECTORS 1\nOBSERVABLES 0\nERROR(0.5) D0=1\n" % q
    assert run(model, "sample_dem", "--shots", 4, "--seed", 1).count(b"\n") == 4 + 2 * (q > 2)


def test_command_errors(folder, capsys):
    (folder / "bad").write_text("0000\n00x0\n")
    assert main(["m2d", "--circuit", str(folder / "c.stim"), "--in", str(folder / "bad"), "--out",
                 str(folder / "out")]) == 1
    assert "line 2" in capsys.readouterr().err and not (folder / "out").exists()
    assert main(["m2d", "--circuit", str(folder / "c.stim"), "--in", str(folder / "none")]) == 1
    assert main(["convert", "--in", str(folder / "bad")]) == 1
    (folder / "bad.dem").write_text("error(0.1) D0\nerr D1\n")
    assert main(["sample_dem", "--in", str(folder / "bad.dem")]) == 2
    assert "line 2" in capsys.readouterr().err


@pytest.mark.parametrize("fmt", ["01", "b8", "r8", "dets", "hits", "ptb64"])
def test_detect_options_equal_stim(tmp_path, fmt):
    """A circuit without noise, so that the two samplers give the same shots."""
    stim = pytest.importorskip("stim")
    (tmp_path / "c.stim").write_text("X 0\nM 0 1\nDETECTOR rec[-2]\nDETECTOR rec[-1]\nX_ERROR(1) 0\nM 0\n"
                                     "OBSERVABLE_INCLUDE(0) rec[-1] rec[-3]\n")
    for tool, run in (("stim", lambda *a: _stim_main(stim, *a)), ("sdim", _run)):
        # Stim's dets files hold the observables without a flag, and it refuses --obs_out and --append_observables there.
        plain = tool == "stim" and fmt == "dets"
        if fmt != "dets":
            run("detect", "--in", tmp_path / "c.stim", "--shots", 128, "--out", tmp_path / f"{tool}.d", "--out_format",
                fmt, "--obs_out", tmp_path / f"{tool}.o", "--obs_out_format", "01")
        run("detect", "--in", tmp_path / "c.stim", "--shots", 128, "--out", tmp_path / f"{tool}.a", "--out_format", fmt,
            *(() if plain else ("--append_observables",)))
    for name in ("a",) if fmt == "dets" else ("d", "o", "a"):
        assert (tmp_path / f"sdim.{name}").read_bytes() == (tmp_path / f"stim.{name}").read_bytes(), name


def test_sample_equals_stim_without_noise(tmp_path):
    stim = pytest.importorskip("stim")
    (tmp_path / "c.stim").write_text("X 0\nCX sweep[0] 1\nM 0 1\nR 1\nCX rec[-2] 1\nM 1\n")
    assert from_stim((tmp_path / "c.stim").read_text()).num_sweep_bits == 1
    for fmt in FORMATS:
        for tool, run in (("stim", lambda *a: _stim_main(stim, *a)), ("sdim", _run)):
            run("sample", "--in", tmp_path / "c.stim", "--shots", 64, "--out", tmp_path / tool, "--out_format", fmt)
        assert (tmp_path / "sdim").read_bytes() == (tmp_path / "stim").read_bytes(), fmt


def _off(monkeypatch):
    monkeypatch.setattr(gatedata, "_SWEEP_VALUES", False)
    monkeypatch.setattr(gatedata, "_TAGS", False)


def test_the_library_refuses_sweeps_and_drops_tags_by_default(monkeypatch):
    _off(monkeypatch)
    with pytest.raises(ValueError, match="sweep"):
        from_stim("CX sweep[0] 0")
    assert from_stim("X[a] 0").operations[0].tag == ""
    with pytest.raises(ValueError):
        Circuit(1, 2).add_gate("SWEEP", 0, index=0, pauli="X")


@pytest.mark.parametrize("verb", ["sample", "m2d", "convert", "analyze_errors"])
def test_the_commands_turn_sweeps_and_tags_on_and_off_again(verb, tmp_path, monkeypatch):
    _off(monkeypatch)
    circuit, out = tmp_path / "c.stim", tmp_path / "out"
    circuit.write_text("R 0\nCX sweep[0] 0\nX_ERROR[a](0.1) 0\nM 0\nDETECTOR[d] rec[-1]\n", encoding="utf-8")
    (tmp_path / "m").write_bytes(b"1\n")
    argv = {"sample": ["--in", circuit], "m2d": ["--circuit", circuit, "--in", tmp_path / "m", "--sweep",
                                                 tmp_path / "m"],
            "convert": ["--circuit", circuit, "--types", "M", "--in", tmp_path / "m"],
            "analyze_errors": ["--in", circuit, "--keep_tags"]}[verb]
    assert main([verb, *map(str, argv), "--out", str(out)]) == 0
    expected = {"sample": (b"0\n", b"1\n"), "m2d": (b"0\n",), "convert": (b"1\n",)}.get(verb)
    assert out.read_bytes() in expected if expected else b"error[a](0.1" in out.read_bytes()
    assert gatedata._SWEEP_VALUES is False and gatedata._TAGS is False


def test_detect_stays_as_it_was(tmp_path, monkeypatch):
    _off(monkeypatch)
    path = tmp_path / "c.stim"
    path.write_text("CX sweep[0] 0\nM 0\nDETECTOR rec[-1]\n", encoding="utf-8")
    assert main(["detect", "--in", str(path), "--shots", "1", "--out", str(tmp_path / "out")]) != 0
