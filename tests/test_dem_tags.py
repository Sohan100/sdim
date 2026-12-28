"""Tags on the lines of error models, against stim at q = 2 and by round trips at other q."""
import numpy as np
import pytest

import sdim.gatedata as gatedata
from sdim import Circuit
from sdim.dem import DetectorErrorModel
from sdim._tags import TaggedModel
from sdim.__main__ import main
from sdim.stim_io import from_stim

TEXT = r"""R 0 1
X_ERROR[a b](0.1) 0
X_ERROR(0.2) 1
X_ERROR[x\Cy](0.05) 1
M 0 1
DETECTOR[d](1) rec[-2]
DETECTOR rec[-1]
DETECTOR[e] rec[-1]
DETECTOR[quiet] rec[-1] rec[-1]
OBSERVABLE_INCLUDE[o](0) rec[-1]
"""


@pytest.fixture(autouse=True)
def switches_on(monkeypatch):
    """Sweep values and tags are off in the library. These tests turn them on."""
    monkeypatch.setattr(gatedata, "_SWEEP_VALUES", True)
    monkeypatch.setattr(gatedata, "_TAGS", True)


def _facts(dem):
    """What the lines of a stim model say, tags included."""
    errors, detectors, observables = {}, {}, {}
    for e in dem.flattened():
        targets = tuple(str(t) for t in e.targets_copy())
        if e.type == "error":
            errors[e.tag, targets] = e.args_copy()[0]
        elif e.type == "detector":
            detectors[targets] = e.tag
        else:
            observables[targets] = e.tag
    return errors, detectors, observables


def _tags_of(facts):
    return ({k: v for k, v in facts[1].items() if v}, {k: v for k, v in facts[2].items() if v})


def test_stim_text_agrees_with_stim():
    stim = pytest.importorskip("stim")
    theirs = stim.Circuit(TEXT).detector_error_model()
    model = TaggedModel.from_circuit(from_stim(TEXT))
    mine = stim.DetectorErrorModel(model.to_stim())
    assert _facts(mine)[0] == pytest.approx(_facts(theirs)[0], rel=1e-9)
    assert _tags_of(_facts(mine)) == _tags_of(_facts(theirs))
    assert (mine.num_detectors, mine.num_observables) == (theirs.num_detectors, theirs.num_observables)
    # Stim's own text reads, and writes back as stim would read it.
    again = TaggedModel.from_stim(str(theirs))
    assert _facts(stim.DetectorErrorModel(again.to_stim()))[0] == pytest.approx(_facts(theirs)[0], rel=1e-12)
    assert _tags_of(_facts(stim.DetectorErrorModel(again.to_stim()))) == _tags_of(_facts(theirs))


def test_stim_text_reads_without_stim():
    text = "error[a](0.25) D0 ^ D1 L0\nrepeat 2 {\n    detector[t] D0\n    shift_detectors 1\n}\nlogical_observable[o] L0\n"
    model = TaggedModel.from_stim(text)
    assert list(model.parts) == ["a"]
    assert model.detector_tags == {0: "t", 1: "t"} and model.observable_tags == {0: "o"}
    assert TaggedModel.from_stim(model.to_stim()).to_stim() == model.to_stim()


def test_stim_text_refusals():
    with pytest.raises(ValueError, match="at most 1/2"):
        TaggedModel.from_stim("error(0.75) D0\n")
    c = Circuit(1, 3)
    c.add_gate("N1", 0, prob=0.1, tag="a")
    c.add_gate("M", 0)
    c.add_gate("DETECTOR", expr="rec[-1]")
    with pytest.raises(ValueError, match="q = 3"):
        TaggedModel.from_circuit(c).to_stim()


def _circuit(q):
    c = Circuit(2, q)
    c.add_gate("N1", 0, prob=0.1, tag='n "1" ] #')
    c.add_gate("N1", 1, prob=0.2)
    c.add_gate("M", 0)
    c.add_gate("M", 1)
    c.add_gate("DETECTOR", expr="rec[-2]", tag="first")
    c.add_gate("DETECTOR", expr="rec[-1]")
    c.add_gate("LOGICAL_OBSERVABLE", expr="rec[-1]", tag="obs é")
    return c


@pytest.mark.parametrize("q", [2, 3, 5, 257])
def test_own_text_keeps_detector_and_observable_tags(q, tmp_path):
    model = TaggedModel.from_circuit(_circuit(q))
    assert model.detector_tags == {0: "first"} and model.observable_tags == {0: "obs é"}
    model.parts['n "1" ] #'].detector_labels[0] = "label"
    path = tmp_path / "model.txt"
    for _ in range(2):
        path.write_text(str(model), encoding="utf-8")
        again = TaggedModel.read_from_file(path)
        assert str(again) == str(model)
        assert (again.detector_tags, again.observable_tags) == (model.detector_tags, model.observable_tags)
        model = again


@pytest.mark.parametrize("q", [2, 5])
def test_analyze_errors_keeps_tags(q, tmp_path):
    path, out = tmp_path / "c.stim", tmp_path / "m.dem"
    path.write_text(TEXT if q == 2 else "R 0\nX_ERROR[a](0.1) 0\nM 0\nDETECTOR[d] rec[-1]\n", encoding="utf-8")
    extra = [] if q == 2 else ["--dimension", str(q)]
    assert main(["analyze_errors", "--in", str(path), "--out", str(out), "--keep_tags", *extra]) == 0
    text = out.read_text(encoding="utf-8")
    assert ("error[a b](0.10000000000000001) D0\n" in text) if q == 2 else ('TAG "a" ERROR' in text and 'TAG "d" DETECTOR D0' in text)
    assert main(["analyze_errors", "--in", str(path), "--out", str(out), *extra]) == 0
    assert "[" not in out.read_text(encoding="utf-8").replace("ERROR[", "") or q != 2
    assert main(["analyze_errors", "--in", str(path), "--keep_tags", "--erasure", *extra]) != 0


def test_a_tagged_model_has_the_law_of_the_plain_one():
    from tests._law import dem_law

    c = _circuit(3)
    np.testing.assert_allclose(dem_law(TaggedModel.from_circuit(c).without_tags()),
                               dem_law(DetectorErrorModel.from_circuit(c)), atol=1e-12)


@pytest.mark.parametrize("q", [2, 3])
def test_tagged_dem_respects_expectation_choice(q, tmp_path, capsys):
    from sdim import shift

    path, out = tmp_path / "columns.stim", tmp_path / "columns.dem"
    path.write_text("H 0\nX_ERROR[a](0.1) 0\nM 1\nDETECTOR[d] rec[-1]\nPAULI_EXPECTATION(0) Z0\n")
    args = ["analyze_errors", "--in", str(path), "--out", str(out), "--keep_tags", "--dimension", str(q)]
    if q == 2:
        assert main(args) == 0
        assert shift.load(out).num_observables == 1
    else:
        assert main(args) == 4
        assert "--no-expectations" in capsys.readouterr().err
        assert not out.exists()
    assert main(args + ["--no-expectations"]) == 0
    model = shift.load(out)
    assert (model.format, model.dimension, model.num_observables) == ("dem", q, 0)
